#!/usr/bin/env python3
"""Bundle 1 (1x H200): Triton v2 27-cache benchmark + continuous PPL & layer
sensitivity + ceiling-breaking hard RULER & 32K/64K quality suite.

Loads Qwen3-4B-Instruct-2507 ONCE to conserve GPU-hours.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

from bonsai_bench import fused, fused_v2, packed
from bonsai_bench.codecs import Precision, builtin_codecs, load_precision
from bonsai_bench.continuation import continue_from_prefill, prefill
from bonsai_bench.hf import head_dim
from bonsai_bench.kv import _layers
from bonsai_bench.runner import MODEL, MODEL_REVISION, load_pinned_model, read_samples
from bonsai_bench.ruler import read_jsonl, score_prediction


def sha_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def sync(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class JitGuard:
    def __init__(self):
        self.runtime = triton.knobs.runtime
        self.prev = self.runtime.jit_cache_hook
        self.strict = False
        self.misses = 0
        self.runtime.jit_cache_hook = self._hook

    def _hook(self, **info):
        if self.strict:
            self.misses += 1
            raise RuntimeError(f"Triton JIT miss during timed interval: {info.get('repr')}")
        if self.prev is not None:
            return self.prev(**info)
        return None

    def close(self):
        self.runtime.jit_cache_hook = self.prev


def bench_stage(fn, device: str, guard: JitGuard, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        out = fn()
        del out
    sync(device)
    times = []
    peak_extra = 0
    guard.strict = True
    try:
        for _ in range(repeats):
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
            sync(device)
            t0 = time.perf_counter_ns()
            out = fn()
            sync(device)
            dt = (time.perf_counter_ns() - t0) / 1e6
            peak = max(0, torch.cuda.max_memory_allocated(device) - base)
            peak_extra = max(peak_extra, peak)
            times.append(dt)
            del out
    finally:
        guard.strict = False
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "repeats": times,
        "peak_extra_mib": peak_extra / (1024 ** 2),
    }


def run_codec_v2_benchmark(model, device: str, out_dir: Path) -> dict:
    samples = read_samples([ROOT / "data/ruler/pilot-smoke.jsonl"])
    hd = head_dim(model)
    arena = torch.empty(2_600_000_000, dtype=torch.uint8, device=device)
    guard = JitGuard()
    rows = []
    verifications = []
    try:
        for sample in samples:
            ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
            state = prefill(model, ids)
            for pname in ("bf16", "int8", "int4"):
                spec = load_precision(pname, head_dim=hd)
                # Strict wire-byte and bit-exact decoded tensor verification.
                p_ref = packed.encode_cache(state.cache, spec)
                p_v1 = fused.encode_cache(state.cache, spec)
                p_v2 = fused_v2.encode_cache(state.cache, spec)
                p_v2_arena = fused_v2.encode_cache_into(state.cache, spec, arena)
                assert p_v2.metadata_bytes() == p_ref.metadata_bytes(), "v2 metadata mismatch"
                assert torch.equal(p_v1.buffer, p_ref.buffer), "v1 wire mismatch"
                assert torch.equal(p_v2.buffer, p_ref.buffer), "v2 wire mismatch"
                assert torch.equal(p_v2_arena.buffer, p_ref.buffer), "v2 arena wire mismatch"
                d_ref = packed.decode_cache(p_ref, device=device, as_legacy=True)
                d_v1 = fused.decode_cache(p_v1, device=device, as_legacy=True)
                d_v2 = fused_v2.decode_cache(p_v2, device=device, as_legacy=True)
                for (rk, rv), (k1, v1), (k2, v2) in zip(d_ref, d_v1, d_v2):
                    assert torch.equal(k1, rk) and torch.equal(v1, rv)
                    assert torch.equal(k2, rk) and torch.equal(v2, rv)
                if pname == "bf16":
                    for (ok, ov), (k2, v2) in zip(_layers(state.cache), d_v2):
                        assert torch.equal(ok, k2) and torch.equal(ov, v2)
                verifications.append({
                    "sample_id": sample["sample_id"],
                    "context_tokens": sample["context_tokens"],
                    "precision": pname,
                    "payload_bytes": p_ref.payload_nbytes,
                    "payload_sha256": sha_tensor(p_ref.buffer),
                    "exact_v1_v2_ref": True,
                })
                del d_ref, d_v1, d_v2, p_v1, p_v2, p_v2_arena

                # Benchmark all 4 variants.
                for bname, enc_fn, dec_fn in (
                    ("pytorch_packed_v1", lambda: packed.encode_cache(state.cache, spec), lambda: packed.decode_cache(p_ref, device=device)),
                    ("triton_packed_v1", lambda: fused.encode_cache(state.cache, spec), lambda: fused.decode_cache(p_ref, device=device)),
                    ("triton_packed_v2", lambda: fused_v2.encode_cache(state.cache, spec), lambda: fused_v2.decode_cache(p_ref, device=device)),
                    ("triton_packed_v2_arena", lambda: fused_v2.encode_cache_into(state.cache, spec, arena), lambda: fused_v2.decode_cache(p_ref, device=device)),
                ):
                    enc_stats = bench_stage(enc_fn, device, guard)
                    dec_stats = bench_stage(dec_fn, device, guard)
                    rows.append({
                        "sample_id": sample["sample_id"],
                        "context_tokens": sample["context_tokens"],
                        "input_length": sample["input_length"],
                        "precision": pname,
                        "backend": bname,
                        "payload_bytes": p_ref.payload_nbytes,
                        "encode": enc_stats,
                        "decode": dec_stats,
                        "combined_ms": enc_stats["median_ms"] + dec_stats["median_ms"],
                    })
                del p_ref
            del state, ids
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        guard.close()
        del arena
        torch.cuda.empty_cache()

    # Aggregate median across the 3 prompts per (context, precision, backend).
    summary = []
    for ctx in (4096, 8192, 16384):
        for pname in ("bf16", "int8", "int4"):
            for bname in ("pytorch_packed_v1", "triton_packed_v1", "triton_packed_v2", "triton_packed_v2_arena"):
                cell = [r for r in rows if r["context_tokens"] == ctx and r["precision"] == pname and r["backend"] == bname]
                summary.append({
                    "context_tokens": ctx,
                    "precision": pname,
                    "backend": bname,
                    "encode_ms": statistics.median(r["encode"]["median_ms"] for r in cell),
                    "decode_ms": statistics.median(r["decode"]["median_ms"] for r in cell),
                    "combined_ms": statistics.median(r["combined_ms"] for r in cell),
                    "encode_peak_extra_mib": statistics.median(r["encode"]["peak_extra_mib"] for r in cell),
                    "decode_peak_extra_mib": statistics.median(r["decode"]["peak_extra_mib"] for r in cell),
                })
    result = {"status": "PASS", "verified_cells": len(verifications), "summary": summary, "rows": rows, "verifications": verifications}
    (out_dir / "codec_v2_bench.json").write_text(json.dumps(result, indent=2) + "\n")
    print("[2A] Codec v2 benchmark PASS:", len(verifications), "cells verified", flush=True)
    for s in summary:
        if s["context_tokens"] == 16384:
            print(f"  16K {s['precision']:4s} {s['backend']:22s} enc={s['encode_ms']:6.2f}ms dec={s['decode_ms']:6.2f}ms sum={s['combined_ms']:6.2f}ms", flush=True)
    return result


@torch.inference_mode()
def handoff_eval_window(model, window: torch.Tensor, prefix_len: int, precision: Precision,
                        ref_logits: torch.Tensor | None = None):
    ids = window.unsqueeze(0).to(model.device)
    out = model(input_ids=ids[:, :prefix_len], use_cache=True)
    if precision.name == "bf16":
        cache = out.past_key_values
    else:
        pkt = fused_v2.encode_cache(out.past_key_values, precision)
        cache = fused_v2.decode_cache(pkt, device=model.device)
    out2 = model(input_ids=ids[:, prefix_len:], past_key_values=cache, use_cache=True)
    logits = out2.logits[0, :-1].float()
    targets = ids[0, prefix_len + 1:]
    nll = F.cross_entropy(logits, targets, reduction="sum").item()
    kl = 0.0
    top1_agree = 0
    if ref_logits is not None:
        p = F.log_softmax(ref_logits, dim=-1)
        q = F.log_softmax(logits, dim=-1)
        kl = F.kl_div(q, p, log_target=True, reduction="sum").item()
        top1_agree = int((logits.argmax(-1) == ref_logits.argmax(-1)).sum().item())
    return nll, int(targets.numel()), kl, top1_agree, (logits if ref_logits is None else None)


def run_ppl_and_layer_sensitivity(model, tokenizer, device: str, out_dir: Path) -> tuple[dict, list[int]]:
    essay_text = json.loads((ROOT / "data/ruler/PaulGrahamEssays.json").read_text())["text"]
    tokens = tokenizer(essay_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    hd = head_dim(model)
    num_layers = model.config.num_hidden_layers

    # 1. Per-layer INT4 sensitivity on 8 windows of 4096 tokens (2048 prefix -> 2048 suffix).
    bf16_c = builtin_codecs(hd)["bf16"]
    int4_c = builtin_codecs(hd)["int4"]
    int8_c = builtin_codecs(hd)["int8"]

    sens_windows = [tokens[i * 4096:(i + 1) * 4096] for i in range(8)]
    ref_logits_list = []
    base_nll = base_cnt = 0
    for w in sens_windows:
        nll, cnt, _, _, lg = handoff_eval_window(model, w, 2048, Precision("bf16", bf16_c))
        base_nll += nll
        base_cnt += cnt
        ref_logits_list.append(lg.cpu())
    base_ppl = math.exp(base_nll / base_cnt)

    layer_sens = []
    for layer_idx in range(num_layers):
        prec = Precision(f"int4@L{layer_idx}", bf16_c, ((layer_idx, layer_idx + 1, int4_c),))
        nll = cnt = kl = agree = 0
        for w, rlg in zip(sens_windows, ref_logits_list):
            wn, wc, wkl, wag, _ = handoff_eval_window(model, w, 2048, prec, rlg.to(device))
            nll += wn; cnt += wc; kl += wkl; agree += wag
        ppl = math.exp(nll / cnt)
        layer_sens.append({
            "layer": layer_idx,
            "ppl": ppl,
            "delta_ppl": ppl - base_ppl,
            "mean_kl": kl / cnt,
            "top1_agree": agree / cnt,
        })
    del ref_logits_list
    torch.cuda.empty_cache()

    ranked = sorted(layer_sens, key=lambda r: r["mean_kl"], reverse=True)
    top6_layers = sorted(r["layer"] for r in ranked[:6])
    top4_layers = sorted(r["layer"] for r in ranked[:4])

    def make_mixed(name: str, protected: list[int]) -> Precision:
        overrides = tuple((l, l + 1, int8_c) for l in protected)
        return Precision(name, int4_c, overrides)

    # 2. Continuous handoff PPL & KL across 4K (12 windows) and 8K (6 windows).
    eval_specs = [
        ("bf16", load_precision("bf16", head_dim=hd)),
        ("int8", load_precision("int8", head_dim=hd)),
        ("int4", load_precision("int4", head_dim=hd)),
        ("int4-pertoken", load_precision("int4-pertoken", head_dim=hd)),
        ("atom-kv4", load_precision("atom-kv4", head_dim=hd)),
        ("mixed_top4", make_mixed("mixed_top4", top4_layers)),
        ("mixed_top6", make_mixed("mixed_top6", top6_layers)),
    ]
    ppl_rows = []
    for seqlen, nwin in ((4096, 12), (8192, 6)):
        prefix_len = seqlen // 2
        wins = [tokens[i * seqlen:(i + 1) * seqlen] for i in range(nwin)]
        refs = []
        bf_nll = bf_cnt = 0
        for w in wins:
            wn, wc, _, _, lg = handoff_eval_window(model, w, prefix_len, eval_specs[0][1])
            bf_nll += wn; bf_cnt += wc
            refs.append(lg.cpu())
        bf_ppl = math.exp(bf_nll / bf_cnt)
        ppl_rows.append({"seqlen": seqlen, "windows": nwin, "precision": "bf16",
                         "ppl": bf_ppl, "delta_ppl": 0.0, "mean_kl": 0.0, "top1_agree": 1.0})
        for pname, spec in eval_specs[1:]:
            nll = cnt = kl = agree = 0
            for w, rlg in zip(wins, refs):
                wn, wc, wkl, wag, _ = handoff_eval_window(model, w, prefix_len, spec, rlg.to(device))
                nll += wn; cnt += wc; kl += wkl; agree += wag
            ppl = math.exp(nll / cnt)
            ppl_rows.append({"seqlen": seqlen, "windows": nwin, "precision": pname,
                             "ppl": ppl, "delta_ppl": ppl - bf_ppl,
                             "mean_kl": kl / cnt, "top1_agree": agree / cnt})
        del refs
        torch.cuda.empty_cache()

    res = {
        "corpus": "PaulGrahamEssays.json",
        "base_4k_ppl": base_ppl,
        "top4_sensitive_layers": top4_layers,
        "top6_sensitive_layers": top6_layers,
        "layer_sensitivity": layer_sens,
        "handoff_ppl": ppl_rows,
    }
    (out_dir / "ppl_and_sensitivity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[2B] PPL & Layer Sensitivity PASS. Top-6 sensitive layers: {top6_layers}", flush=True)
    for r in ppl_rows:
        print(f"  {r['seqlen']} {r['precision']:14s} ppl={r['ppl']:.4f} dPPL={r['delta_ppl']:+.4f} KL={r['mean_kl']:.5f} top1={r['top1_agree']*100:.2f}%", flush=True)
    return res, top6_layers


@torch.inference_mode()
def run_stress_quality_suite(model, tokenizer, device: str, top6_layers: list[int], out_dir: Path) -> dict:
    index = json.loads((ROOT / "data/ruler/stress/stress_index.json").read_text())
    hd = head_dim(model)
    int4_c = builtin_codecs(hd)["int4"]
    int8_c = builtin_codecs(hd)["int8"]
    specs = {
        "int8": load_precision("int8", head_dim=hd),
        "int4": load_precision("int4", head_dim=hd),
        "mixed_top6": Precision("mixed_top6", int4_c, tuple((l, l + 1, int8_c) for l in top6_layers)),
    }
    out_jsonl = out_dir / "stress_quality.jsonl"
    completed = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                completed.add((r["sample_id"], r["condition"]))

    eos = model.generation_config.eos_token_id
    pad = model.generation_config.pad_token_id

    with out_jsonl.open("a", buffering=1) as fh:
        for cell in index["cells"]:
            samples = read_jsonl(ROOT / cell["path"])
            for sample in samples:
                sid = sample["sample_id"]
                conds = ["bf16", "int8", "int4", "mixed_top6", "int4_recv_first_tok"]
                if all((sid, c) in completed for c in conds):
                    continue
                ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=device)
                state = prefill(model, ids)
                max_new = sample["max_new_tokens"]

                # 1. BF16 baseline
                bf_gen = continue_from_prefill(model, state, max_new, eos_token_id=eos, pad_token_id=pad)[0].tolist()
                bf_text = tokenizer.decode(bf_gen, skip_special_tokens=True)
                bf_score = score_prediction(bf_text, sample["outputs"])
                if (sid, "bf16") not in completed:
                    row = {"sample_id": sid, "task": sample["task"], "context_tokens": sample["context_tokens"],
                           "input_length": sample["input_length"], "condition": "bf16",
                           "target_recovery": bf_score["target_recovery"],
                           "all_answers_recovered": bf_score["all_answers_recovered"],
                           "first_token_matches_bf16": True, "exact_tokens_match_bf16": True,
                           "prediction": bf_text}
                    fh.write(json.dumps(row) + "\n")

                # 2. Quantized sender-first-token conditions
                for cname, spec in specs.items():
                    if (sid, cname) in completed:
                        continue
                    pkt = fused_v2.encode_cache(state.cache, spec)
                    qcache = fused_v2.decode_cache(pkt, device=device)
                    qgen = continue_from_prefill(
                        model, state.replace_cache(qcache), max_new,
                        eos_token_id=eos, pad_token_id=pad, consume_cache=True,
                    )[0].tolist()
                    qtext = tokenizer.decode(qgen, skip_special_tokens=True)
                    qscore = score_prediction(qtext, sample["outputs"])
                    row = {"sample_id": sid, "task": sample["task"], "context_tokens": sample["context_tokens"],
                           "input_length": sample["input_length"], "condition": cname,
                           "payload_bytes": pkt.payload_nbytes,
                           "target_recovery": qscore["target_recovery"],
                           "all_answers_recovered": qscore["all_answers_recovered"],
                           "first_token_matches_bf16": (qgen[0] == bf_gen[0]),
                           "exact_tokens_match_bf16": (qgen == bf_gen),
                           "prediction": qtext}
                    fh.write(json.dumps(row) + "\n")
                    del pkt, qcache

                # 3. Receiver-selected first token (quantizes prefix[:-1], recomputes last prompt token on receiver!)
                if (sid, "int4_recv_first_tok") not in completed:
                    # Slice prefix[:-1] from already-prefilled BF16 cache (exact prefix KV for causal attention!).
                    prefix_pairs = tuple((k[:, :, :-1, :].contiguous(), v[:, :, :-1, :].contiguous()) for k, v in _layers(state.cache))
                    pkt = fused_v2.encode_cache(prefix_pairs, specs["int4"])
                    qprefix = fused_v2.decode_cache(pkt, device=device)
                    last_tok = ids[:, -1:]
                    pos = torch.tensor([[ids.shape[1] - 1]], dtype=torch.long, device=device)
                    cpos = torch.tensor([ids.shape[1] - 1], dtype=torch.long, device=device)
                    mask = torch.ones((1, ids.shape[1]), dtype=torch.long, device=device)
                    out_last = model(input_ids=last_tok, attention_mask=mask, position_ids=pos,
                                     cache_position=cpos, past_key_values=qprefix, use_cache=True, logits_to_keep=1)
                    rstate = state.replace_cache(out_last.past_key_values)
                    rstate = type(rstate)(state.input_ids, state.attention_mask, out_last.logits[:, -1].clone(), out_last.past_key_values)
                    rgen = continue_from_prefill(
                        model, rstate, max_new, eos_token_id=eos, pad_token_id=pad, consume_cache=True,
                    )[0].tolist()
                    rtext = tokenizer.decode(rgen, skip_special_tokens=True)
                    rscore = score_prediction(rtext, sample["outputs"])
                    row = {"sample_id": sid, "task": sample["task"], "context_tokens": sample["context_tokens"],
                           "input_length": sample["input_length"], "condition": "int4_recv_first_tok",
                           "target_recovery": rscore["target_recovery"],
                           "all_answers_recovered": rscore["all_answers_recovered"],
                           "first_token_matches_bf16": (rgen[0] == bf_gen[0]),
                           "exact_tokens_match_bf16": (rgen == bf_gen),
                           "prediction": rtext}
                    fh.write(json.dumps(row) + "\n")
                    del prefix_pairs, pkt, qprefix, out_last, rstate

                del state, ids
            torch.cuda.empty_cache()

    # Aggregate stress quality summary.
    all_rows = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]
    cells = sorted({(r["context_tokens"], r["task"]) for r in all_rows})
    summary = []
    for ctx, task in cells:
        for cond in ("bf16", "int8", "int4", "mixed_top6", "int4_recv_first_tok"):
            sub = [r for r in all_rows if r["context_tokens"] == ctx and r["task"] == task and r["condition"] == cond]
            if not sub:
                continue
            summary.append({
                "context_tokens": ctx,
                "task": task,
                "condition": cond,
                "count": len(sub),
                "target_recovery_pct": 100.0 * sum(r["target_recovery"] for r in sub) / len(sub),
                "all_answers_pct": 100.0 * sum(1 for r in sub if r["all_answers_recovered"]) / len(sub),
                "first_token_match_pct": 100.0 * sum(1 for r in sub if r["first_token_matches_bf16"]) / len(sub),
                "exact_gen_match_pct": 100.0 * sum(1 for r in sub if r["exact_tokens_match_bf16"]) / len(sub),
            })
    result = {"status": "PASS", "total_rows": len(all_rows), "top6_layers": top6_layers, "summary": summary}
    (out_dir / "stress_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"[2C] Stress Quality Suite PASS: {len(all_rows)} rows", flush=True)
    for s in summary:
        print(f"  {s['context_tokens']:5d} {s['task']:16s} {s['condition']:19s} rec={s['target_recovery_pct']:6.2f}% all={s['all_answers_pct']:6.2f}% tok1={s['first_token_match_pct']:6.2f}%", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    model, tokenizer = load_pinned_model(MODEL, MODEL_REVISION, args.device)
    run_codec_v2_benchmark(model, args.device, args.out_dir)
    _, top6 = run_ppl_and_layer_sensitivity(model, tokenizer, args.device, args.out_dir)
    run_stress_quality_suite(model, tokenizer, args.device, top6, args.out_dir)


if __name__ == "__main__":
    main()
