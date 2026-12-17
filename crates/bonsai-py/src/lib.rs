//! Minimal synchronous Python access to Bonsai's real fabric-lib transport.
//! Python owns CUDA tensors and must retain storage until completion.
use pyo3::{exceptions::PyRuntimeError, prelude::*};

fn pyerr(e: impl std::fmt::Display) -> PyErr { PyRuntimeError::new_err(e.to_string()) }

#[cfg(feature = "fabric")]
mod endpoint {
    use super::*;
    use std::{
        collections::HashMap,
        num::{NonZeroU8, NonZeroU32},
        sync::{
            Arc, Mutex,
            atomic::{AtomicU64, Ordering},
        },
        time::Duration,
    };
    use bonsai_core::{DevicePtr, ImmTag, msg::RemoteRegion};
    use bonsai_transport::{
        ImmWait, MemDevice, Transport, WriteOp,
        fabric::{FabricRemoteRegion, FabricTransport},
    };
    type Local = <FabricTransport as Transport>::Local;

    #[pyclass]
    pub struct FabricEndpoint {
        transport: Arc<FabricTransport>,
        runtime: Arc<tokio::runtime::Runtime>,
        regions: Mutex<HashMap<u64, Local>>,
        waits: Mutex<HashMap<u32, ImmWait>>,
        pending_writes: Mutex<HashMap<u64, tokio::task::JoinHandle<bonsai_core::Result<()>>>>,
        remote_cache: Mutex<HashMap<Vec<u8>, Arc<FabricRemoteRegion>>>,
        next_ticket: AtomicU64,
        cuda_device: u8,
    }

    impl FabricEndpoint {
        fn resolve_cached(&self, descriptor: Vec<u8>) -> PyResult<Arc<FabricRemoteRegion>> {
            let mut cache = self.remote_cache.lock().map_err(pyerr)?;
            if let Some(remote) = cache.get(&descriptor) {
                return Ok(remote.clone());
            }
            let resolved = self
                .transport
                .resolve_remote(&RemoteRegion(descriptor.clone().into()))
                .map_err(pyerr)?;
            // Bound descriptor cache size so dynamic per-request descriptors cannot leak.
            if cache.len() >= 1024 {
                cache.clear();
            }
            cache.insert(descriptor, resolved.clone());
            Ok(resolved)
        }
    }

    #[pymethods]
    impl FabricEndpoint {
        #[new]
        #[pyo3(signature=(cuda_device, nets_per_gpu=1, pin_worker_cpu=0, pin_uvm_cpu=0))]
        fn new(cuda_device: u8, nets_per_gpu: u8, pin_worker_cpu: u16, pin_uvm_cpu: u16) -> PyResult<Self> {
            let _ = (pin_worker_cpu, pin_uvm_cpu);
            if nets_per_gpu == 0 { return Err(pyerr("nets_per_gpu must be positive")); }
            let runtime = Arc::new(tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(pyerr)?);
            let _guard = runtime.enter();
            let transport = Arc::new(FabricTransport::auto(cuda_device as i32, nets_per_gpu as usize).map_err(pyerr)?);
            drop(_guard);
            Ok(Self {
                transport,
                runtime,
                regions: Mutex::new(HashMap::new()),
                waits: Mutex::new(HashMap::new()),
                pending_writes: Mutex::new(HashMap::new()),
                remote_cache: Mutex::new(HashMap::new()),
                next_ticket: AtomicU64::new(1),
                cuda_device,
            })
        }

        fn register_source(&self, ptr: u64, length: u64) -> PyResult<u64> {
            let mut regions = self.regions.lock().map_err(pyerr)?;
            if regions.contains_key(&ptr) { return Err(pyerr("pointer already registered")); }
            let region = self.transport.register_source(DevicePtr(ptr), length, MemDevice::Cuda(self.cuda_device)).map_err(pyerr)?;
            regions.insert(ptr, region);
            Ok(ptr)
        }

        fn register_sink(&self, ptr: u64, length: u64) -> PyResult<(u64, Vec<u8>)> {
            let mut regions = self.regions.lock().map_err(pyerr)?;
            if regions.contains_key(&ptr) { return Err(pyerr("pointer already registered")); }
            let (region, descriptor) = self.transport.register_sink(DevicePtr(ptr), length, MemDevice::Cuda(self.cuda_device)).map_err(pyerr)?;
            regions.insert(ptr, region);
            Ok((ptr, descriptor.0.to_vec()))
        }

        fn unregister(&self, handle: u64) -> PyResult<()> {
            let mut regions = self.regions.lock().map_err(pyerr)?;
            let region = regions.get(&handle).ok_or_else(|| pyerr("unknown registration"))?;
            self.transport.unregister(region).map_err(pyerr)?;
            regions.remove(&handle);
            Ok(())
        }

        fn arm_imm(&self, tag: u32) -> PyResult<()> {
            self.arm_imm_count(tag, 1)
        }

        fn arm_imm_count(&self, tag: u32, count: u32) -> PyResult<()> {
            let expected = NonZeroU32::new(count).ok_or_else(|| pyerr("immediate count must be positive"))?;
            let mut waits = self.waits.lock().map_err(pyerr)?;
            if waits.contains_key(&tag) { return Err(pyerr("immediate already armed")); }
            waits.insert(tag, self.transport.arm_imm(ImmTag(tag), expected).map_err(pyerr)?);
            Ok(())
        }

        fn disarm_imm(&self, tag: u32) -> PyResult<()> {
            let wait = self.waits.lock().map_err(pyerr)?.remove(&tag);
            drop(wait);
            self.transport.disarm_imm(ImmTag(tag));
            Ok(())
        }

        fn wait_imm(&self, py: Python<'_>, tag: u32, timeout: f64) -> PyResult<()> {
            if !timeout.is_finite() || timeout <= 0.0 { return Err(pyerr("timeout must be positive and finite")); }
            let wait = self.waits.lock().map_err(pyerr)?.remove(&tag).ok_or_else(|| pyerr("immediate not armed"))?;
            let runtime = self.runtime.clone();
            let transport = self.transport.clone();
            py.detach(move || runtime.block_on(async move {
                match tokio::time::timeout(Duration::from_secs_f64(timeout), wait).await {
                    Ok(result) => result.map_err(pyerr),
                    Err(_) => { transport.disarm_imm(ImmTag(tag)); Err(pyerr("fabric receive timed out")) }
                }
            }))
        }

        fn write(&self, py: Python<'_>, handle: u64, descriptor: Vec<u8>, length: u64, tag: u32, timeout: f64) -> PyResult<()> {
            self.write_slice(py, handle, 0, descriptor, 0, length, Some(tag), timeout)
        }

        #[pyo3(signature=(handle, src_offset, descriptor, dst_offset, length, tag=None, timeout=120.0))]
        fn write_slice(
            &self,
            py: Python<'_>,
            handle: u64,
            src_offset: u64,
            descriptor: Vec<u8>,
            dst_offset: u64,
            length: u64,
            tag: Option<u32>,
            timeout: f64,
        ) -> PyResult<()> {
            if !timeout.is_finite() || timeout <= 0.0 { return Err(pyerr("timeout must be positive and finite")); }
            let src = self.regions.lock().map_err(pyerr)?.get(&handle).cloned().ok_or_else(|| pyerr("unknown source registration"))?;
            let dst = self.resolve_cached(descriptor)?;
            let runtime = self.runtime.clone();
            let transport = self.transport.clone();
            py.detach(move || runtime.block_on(async move {
                let op = WriteOp {
                    src,
                    src_offset,
                    len: length,
                    dst,
                    dst_offset,
                    imm: tag.map(ImmTag),
                    shards: NonZeroU8::new(transport.nets_per_gpu()),
                };
                tokio::time::timeout(Duration::from_secs_f64(timeout), transport.write(op)).await
                    .map_err(|_| pyerr("fabric write timed out; worker must terminate before storage is reused"))?.map_err(pyerr)
            }))
        }

        #[pyo3(signature=(handle, src_offset, descriptor, dst_offset, length, tag=None))]
        fn submit_write(
            &self,
            handle: u64,
            src_offset: u64,
            descriptor: Vec<u8>,
            dst_offset: u64,
            length: u64,
            tag: Option<u32>,
        ) -> PyResult<u64> {
            let src = self.regions.lock().map_err(pyerr)?.get(&handle).cloned().ok_or_else(|| pyerr("unknown source registration"))?;
            let dst = self.resolve_cached(descriptor)?;
            let transport = self.transport.clone();
            let op = WriteOp {
                src,
                src_offset,
                len: length,
                dst,
                dst_offset,
                imm: tag.map(ImmTag),
                shards: NonZeroU8::new(transport.nets_per_gpu()),
            };
            let task = self.runtime.spawn(async move { transport.write(op).await });
            let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
            self.pending_writes.lock().map_err(pyerr)?.insert(ticket, task);
            Ok(ticket)
        }

        fn wait_write(&self, py: Python<'_>, ticket: u64, timeout: f64) -> PyResult<()> {
            if !timeout.is_finite() || timeout <= 0.0 { return Err(pyerr("timeout must be positive and finite")); }
            let task = self.pending_writes.lock().map_err(pyerr)?.remove(&ticket)
                .ok_or_else(|| pyerr("unknown write ticket"))?;
            let runtime = self.runtime.clone();
            py.detach(move || runtime.block_on(async move {
                match tokio::time::timeout(Duration::from_secs_f64(timeout), task).await {
                    Ok(Ok(result)) => result.map_err(pyerr),
                    Ok(Err(join_err)) => Err(pyerr(join_err)),
                    Err(_) => Err(pyerr("fabric async write timed out; worker must terminate before storage is reused")),
                }
            }))
        }

        fn wait_all_writes(&self, py: Python<'_>, tickets: Vec<u64>, timeout: f64) -> PyResult<()> {
            if !timeout.is_finite() || timeout <= 0.0 { return Err(pyerr("timeout must be positive and finite")); }
            let mut tasks = Vec::with_capacity(tickets.len());
            {
                let mut pending = self.pending_writes.lock().map_err(pyerr)?;
                for ticket in tickets {
                    let task = pending.remove(&ticket).ok_or_else(|| pyerr("unknown write ticket"))?;
                    tasks.push(task);
                }
            }
            let runtime = self.runtime.clone();
            py.detach(move || runtime.block_on(async move {
                let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(timeout);
                for task in tasks {
                    match tokio::time::timeout_at(deadline, task).await {
                        Ok(Ok(Ok(()))) => {}
                        Ok(Ok(Err(e))) => return Err(pyerr(e)),
                        Ok(Err(join_err)) => return Err(pyerr(join_err)),
                        Err(_) => return Err(pyerr("fabric async write batch timed out; worker must terminate before storage is reused")),
                    }
                }
                Ok(())
            }))
        }

        #[getter]
        fn link_bps(&self) -> u64 { self.transport.link_bps() }
        #[getter]
        fn nets_per_gpu(&self) -> u8 { self.transport.nets_per_gpu() }
    }
}

#[pymodule]
fn bonsai(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "fabric")]
    m.add_class::<endpoint::FabricEndpoint>()?;
    Ok(())
}
