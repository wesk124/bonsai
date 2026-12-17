"""Multi-GPU shared-context subagent swarm broadcast planners & execution primitives.

Supports four comparable fan-out topologies for 1 prefill GPU -> K decode subagents:
  1. independent_prefill : each subagent prefills shared prefix + its own suffix
  2. star_rdma           : prefill GPU encodes once and RDMA-writes to all K peers (O(K) NIC)
  3. binomial_tree_rdma  : quantized wire frame forwarded across peers in ceil(log2(K+1)) hops
  4. hierarchical_nvlink : 1x inter-node RDMA per remote node + intra-node NVLink broadcast
"""
from __future__ import annotations

import dataclasses
import math


@dataclasses.dataclass(frozen=True)
class BroadcastTransfer:
    round_idx: int
    src_rank: int
    dst_rank: int
    link: str  # "rdma" | "nvlink"


def plan_star_broadcast(num_ranks: int, *, link: str = "rdma") -> list[BroadcastTransfer]:
    """Rank 0 sends directly to ranks 1..num_ranks-1 in a single parallel/sequential fan-out."""
    if num_ranks < 1:
        raise ValueError("num_ranks must be >= 1")
    return [BroadcastTransfer(0, 0, dst, link) for dst in range(1, num_ranks)]


def plan_binomial_tree_broadcast(num_ranks: int, *, link: str = "rdma") -> list[BroadcastTransfer]:
    """O(log2(N)) binomial-tree broadcast schedule rooted at rank 0.

    Every rank receives the compact quantized wire frame exactly once, then
    simultaneously forwards it to its tree children while decoding locally.
    """
    if num_ranks < 1:
        raise ValueError("num_ranks must be >= 1")
    transfers: list[BroadcastTransfer] = []
    rounds = math.ceil(math.log2(num_ranks)) if num_ranks > 1 else 0
    for r in range(rounds):
        stride = 1 << r
        for src in range(stride):
            dst = src + stride
            if dst < num_ranks:
                transfers.append(BroadcastTransfer(r, src, dst, link))
    return transfers


def plan_hierarchical_broadcast(
    num_nodes: int,
    gpus_per_node: int,
    *,
    inter_node_strategy: str = "binomial_tree",
) -> list[BroadcastTransfer]:
    """Two-level broadcast: inter-node RDMA across node leaders + intra-node NVLink fan-out.

    Global rank layout: ``rank = node_id * gpus_per_node + local_gpu_id``.
    Node 0's GPU 0 (rank 0) sends the quantized frame once per remote node leader
    over RDMA (binomial tree across nodes) while broadcasting locally across
    intra-node GPUs over 900 GB/s NVLink. Each remote node leader immediately
    fans out over its own NVLink as soon as its RDMA write lands.
    """
    if num_nodes < 1 or gpus_per_node < 1:
        raise ValueError("num_nodes and gpus_per_node must be >= 1")
    transfers: list[BroadcastTransfer] = []

    # Step 1: Node 0 intra-node NVLink broadcast can overlap round 0 of inter-node RDMA.
    for local_gpu in range(1, gpus_per_node):
        transfers.append(BroadcastTransfer(0, 0, local_gpu, "nvlink"))

    # Step 2: Inter-node RDMA between node leaders (rank = node * gpus_per_node).
    if inter_node_strategy == "binomial_tree":
        leader_plan = plan_binomial_tree_broadcast(num_nodes, link="rdma")
    elif inter_node_strategy == "star":
        leader_plan = plan_star_broadcast(num_nodes, link="rdma")
    else:
        raise ValueError(f"unsupported inter_node_strategy: {inter_node_strategy!r}")

    node_ready_round: dict[int, int] = {0: 0}
    for t in leader_plan:
        src_rank = t.src_rank * gpus_per_node
        dst_rank = t.dst_rank * gpus_per_node
        transfers.append(BroadcastTransfer(t.round_idx, src_rank, dst_rank, "rdma"))
        node_ready_round[t.dst_rank] = t.round_idx + 1

    # Step 3: Each remote node leader broadcasts across its local GPUs over NVLink
    # in the round immediately after its RDMA payload arrives.
    for node_id in range(1, num_nodes):
        leader = node_id * gpus_per_node
        nv_round = node_ready_round[node_id]
        for local_gpu in range(1, gpus_per_node):
            transfers.append(BroadcastTransfer(nv_round, leader, leader + local_gpu, "nvlink"))

    transfers.sort(key=lambda t: (t.round_idx, 0 if t.link == "rdma" else 1, t.src_rank, t.dst_rank))
    return transfers


def validate_broadcast_plan(num_ranks: int, transfers: list[BroadcastTransfer]) -> None:
    """Verify every non-root rank receives the payload exactly once and never sends before receiving."""
    received_at: dict[int, int] = {0: -1}
    by_round: dict[int, list[BroadcastTransfer]] = {}
    for t in transfers:
        by_round.setdefault(t.round_idx, []).append(t)
    for r in sorted(by_round):
        new_receivers: set[int] = set()
        for t in by_round[r]:
            if t.src_rank not in received_at or received_at[t.src_rank] >= r:
                raise ValueError(f"rank {t.src_rank} sends in round {r} before receiving payload")
            if t.dst_rank in received_at or t.dst_rank in new_receivers:
                raise ValueError(f"rank {t.dst_rank} receives duplicate payload in round {r}")
            if not (0 <= t.dst_rank < num_ranks):
                raise ValueError(f"destination rank {t.dst_rank} out of bounds for {num_ranks}")
            new_receivers.add(t.dst_rank)
        for dst in new_receivers:
            received_at[dst] = r
    missing = set(range(num_ranks)) - set(received_at)
    if missing:
        raise ValueError(f"broadcast plan did not reach ranks: {sorted(missing)}")
