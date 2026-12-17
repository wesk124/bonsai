#!/usr/bin/env python3
"""Generate authentic, publication-grade CS systems paper figures (OSDI / SOSP style):
  - Serif typography matching LaTeX body text, normal-weight labels, subtle dashed grids
  - Muted, print-safe academic palette (no neon/pastel slide colors)
  - Zero exclamation marks, zero cartoon callout bubbles, zero pastel zone fills
  - Real 300-prompt empirical CDFs loaded directly from raw NVIDIA H200 JSONL logs
  - Crisp TikZ-style technical schematics (thin borders, sharp geometry)

Output directory: /mnt/home/jiechen7/projects/HW/report/paper_figs/
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
V3_PATH = REPO_ROOT / "results/analysis-v3/v3_summary.json"
B1_PPL_PATH = REPO_ROOT / "runs/bundle1-20261214/ppl_and_sensitivity.json"
B1_STRESS_PATH = REPO_ROOT / "runs/bundle1-20261214/stress_summary.json"
B3_STREAM_PATH = REPO_ROOT / "runs/bundle3-20261214/streaming_results.json"
B4_SWARM_PATH = REPO_ROOT / "runs/bundle4-20261214/swarm_and_serving_results.json"
RAW_ORIG_DIR = REPO_ROOT / "runs/final-20261107/results"
RAW_NEW_DIR = REPO_ROOT / "runs/fused-final-20261214/results_remote"

OUT_DIR = Path(__file__).resolve().parent / "paper_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Muted, print-safe academic palette (Paul Tol / ColorBrewer inspired)
C_INK = "#1f2933"
C_SLATE = "#4b5563"
C_GRAY = "#9ca3af"
C_BLUE = "#2b5c8f"
C_TEAL = "#1f7a6e"
C_TERRA = "#b85d19"
C_RED = "#a63a3a"
C_PLUM = "#6b4c8a"

# Very light neutral fills for technical schematics only
F_GRAY = "#f5f7f9"
F_BLUE = "#eef4fa"
F_TEAL = "#edf6f4"
F_RED = "#faf0f0"
F_TERRA = "#fbf4ee"
F_PLUM = "#f4f1f8"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.0,
    "axes.labelweight": "normal",
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def rect(ax, x, y, w, h, fc="white", ec="#333333", lw=0.7, ls="-", zorder=2):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(r)
    return r


def arr(ax, x1, y1, x2, y2, color="#333333", lw=0.95, ls="-", rad=0.0, zorder=5):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color="#cbd5e1", linestyle="--", linewidth=0.55, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)


def load_16k_samples(folder: Path) -> dict[str, np.ndarray]:
    out: dict[str, list[float]] = {"bf16": [], "int8": [], "int4": []}
    for fp in sorted(glob.glob(str(folder / "16384-*.jsonl"))):
        with open(fp) as f:
            for line in f:
                r = json.loads(line)
                if r.get("condition") == "transfer" and r.get("precision") in out:
                    val = r.get("handoff_ack_ms")
                    if val is not None:
                        out[r["precision"]].append(float(val))
    return {k: np.sort(np.array(v)) for k, v in out.items()}


# ==============================================================================
# FIG 1: (a) KV CACHE SCHEMATIC (TikZ style) + (b) NETWORK LATENCY WALL
# ==============================================================================
def make_fig1() -> None:
    fig = plt.figure(figsize=(7.2, 2.65))

    # --- Panel (a): Minimalist technical schematic ---
    ax1 = fig.add_axes([0.01, 0.04, 0.455, 0.85])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    ax1.set_title("(a) KV-cache memoization schematic", loc="left", color=C_INK, pad=5)

    # Top: Without KV cache
    rect(ax1, 0.01, 0.67, 0.97, 0.28, fc=F_GRAY, ec="#9ca3af", lw=0.65, ls="--")
    ax1.text(0.035, 0.895, r"Without KV cache: $O(N^2)$ full recomputation", fontsize=7.0, style="italic", color=C_RED, va="center")
    for i, (st, tx) in enumerate([("Step 1", "tokens 1..N"), ("Step 2", "tokens 1..N+1"), ("Step t", "tokens 1..N+t")]):
        bx = 0.04 + i * 0.31
        rect(ax1, bx, 0.71, 0.26, 0.125, fc="white", ec="#64748b", lw=0.65)
        ax1.text(bx + 0.13, 0.798, st, fontsize=6.4, fontweight="bold", color=C_INK, ha="center", va="center")
        ax1.text(bx + 0.13, 0.745, tx, fontsize=6.1, color=C_SLATE, ha="center", va="center")
        if i < 2:
            arr(ax1, bx + 0.265, 0.772, bx + 0.305, 0.772, color="#64748b", lw=0.85)

    # Bottom: With KV cache
    rect(ax1, 0.01, 0.05, 0.97, 0.56, fc="white", ec="#475569", lw=0.75)
    ax1.text(0.035, 0.555, r"With KV cache: $O(N)$ prefill + cached decode lookup", fontsize=7.0, style="italic", color=C_INK, va="center")

    rect(ax1, 0.04, 0.35, 0.25, 0.15, fc=F_BLUE, ec=C_BLUE, lw=0.75)
    ax1.text(0.165, 0.448, "Prefill (once)", fontsize=6.5, fontweight="bold", color=C_BLUE, ha="center", va="center")
    ax1.text(0.165, 0.392, "N prompt tokens", fontsize=6.0, color=C_INK, ha="center", va="center")
    arr(ax1, 0.295, 0.425, 0.355, 0.425, color=C_INK, lw=0.95)

    rect(ax1, 0.36, 0.33, 0.59, 0.18, fc=F_GRAY, ec=C_INK, lw=0.8)
    ax1.text(0.655, 0.478, "KV Cache in HBM (144 KiB/tok, Qwen3-4B)", fontsize=5.55, color=C_INK, ha="center", va="center")
    rect(ax1, 0.385, 0.352, 0.255, 0.09, fc=F_BLUE, ec=C_BLUE, lw=0.65)
    ax1.text(0.5125, 0.397, "Keys K (index)", fontsize=5.9, color=C_BLUE, ha="center", va="center")
    rect(ax1, 0.668, 0.352, 0.255, 0.09, fc=F_TEAL, ec=C_TEAL, lw=0.65)
    ax1.text(0.7955, 0.397, "Values V (data)", fontsize=5.9, color=C_TEAL, ha="center", va="center")

    rect(ax1, 0.04, 0.10, 0.24, 0.15, fc=F_TERRA, ec=C_TERRA, lw=0.75)
    ax1.text(0.16, 0.198, "Decode step", fontsize=6.5, fontweight="bold", color=C_TERRA, ha="center", va="center")
    ax1.text(0.16, 0.142, "1 token query Q", fontsize=6.0, color=C_INK, ha="center", va="center")
    arr(ax1, 0.285, 0.175, 0.360, 0.175, color=C_INK, lw=0.95)

    rect(ax1, 0.365, 0.10, 0.32, 0.15, fc=F_TEAL, ec=C_TEAL, lw=0.75)
    ax1.text(0.525, 0.198, "Attention lookup", fontsize=6.5, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax1.text(0.525, 0.142, r"$\mathrm{softmax}(QK^\top)V$", fontsize=6.2, color=C_INK, ha="center", va="center")
    arr(ax1, 0.655, 0.325, 0.555, 0.255, color=C_INK, lw=0.9, rad=-0.12)

    arr(ax1, 0.690, 0.175, 0.750, 0.175, color=C_INK, lw=0.95)
    rect(ax1, 0.755, 0.115, 0.195, 0.12, fc="white", ec=C_INK, lw=0.8)
    ax1.text(0.8525, 0.175, "Next token", fontsize=6.4, fontweight="bold", color=C_INK, ha="center", va="center")

    # --- Panel (b): Network latency wall (clean, no pastel zones) ---
    ax2 = fig.add_axes([0.555, 0.20, 0.425, 0.69])
    ctx_k = np.array([4, 8, 16, 32, 64, 128, 256], dtype=float)
    kv_gb = ctx_k * 1024.0 * 327680.0 / 1e9  # Llama-3-70B BF16 (8:1 GQA)

    for bw_g, col, ls, mk, lbl in [
        (25,  C_RED,   "-",  "o", "25 Gbps Ethernet"),
        (100, C_TERRA, "--", "s", "100 Gbps Ethernet"),
        (400, C_BLUE,  "-.", "^", "400 Gbps InfiniBand"),
        (800, C_SLATE, ":",  "D", "800 Gbps next-gen"),
    ]:
        t_ms = kv_gb / (bw_g * 0.85 / 8.0) * 1000.0
        ax2.plot(ctx_k, t_ms, ls=ls, marker=mk, color=col, lw=1.35, ms=3.4, mfc="white", mew=1.0, label=lbl, zorder=4)
        ax2.text(256 * 1.12, t_ms[-1], f"{t_ms[-1]/1000:.1f} s", fontsize=6.6, color=col, va="center")

    ax2.axhline(100, color="#333333", linestyle="--", linewidth=0.8, zorder=2)
    ax2.text(350, 72, "100 ms budget", fontsize=6.4, style="italic", color="#333333", ha="right", va="top")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlim(3.5, 435)
    ax2.set_ylim(10, 60000)
    ax2.set_xticks([4, 16, 64, 256])
    ax2.set_xticklabels(["4K\n(1.3 GB)", "16K\n(5.4 GB)", "64K\n(21.5 GB)", "256K\n(85.9 GB)"])
    ax2.set_yticks([10, 100, 1000, 10000])
    ax2.set_yticklabels(["10 ms", "100 ms", "1 s", "10 s"])
    ax2.minorticks_off()
    style_ax(ax2, "both")
    ax2.set_xlabel("Context length & raw 16-bit KV size (70B, 8:1 GQA)", labelpad=3)
    ax2.set_ylabel("Transfer latency (1 user)", labelpad=3)
    ax2.set_title("(b) Uncompressed KV transfer latency", loc="left", color=C_INK, pad=5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, borderpad=0.3)

    fig.savefig(OUT_DIR / "fig1_kv_and_network_wall.png")
    plt.close(fig)
    print("SAVED fig1_kv_and_network_wall.png")


# ==============================================================================
# FIG 2: (a) FOUR-STAGE ARCHITECTURE (TikZ style) + (b) ASYMMETRIC GROUP-32
# ==============================================================================
def make_fig2() -> None:
    fig = plt.figure(figsize=(7.2, 2.80))

    # --- Panel (a): Crisp engineering block diagram ---
    ax1 = fig.add_axes([0.01, 0.03, 0.605, 0.86])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    ax1.set_title("(a) Bonsai four-stage zero-copy transfer pipeline", loc="left", color=C_INK, pad=5)

    # Hardware boundary frames (subtle dashed borders like real systems diagrams)
    rect(ax1, 0.01, 0.05, 0.452, 0.89, fc=F_GRAY, ec="#94a3b8", lw=0.7, ls="--", zorder=1)
    ax1.text(0.236, 0.905, "Sender GPU (Prefill)", fontsize=6.7, fontweight="bold", color=C_INK, ha="center", va="center")

    rect(ax1, 0.482, 0.05, 0.238, 0.89, fc="white", ec="#94a3b8", lw=0.7, ls="--", zorder=1)
    ax1.text(0.601, 0.905, "400G RDMA Fabric", fontsize=6.1, fontweight="bold", color=C_INK, ha="center", va="center")

    rect(ax1, 0.740, 0.05, 0.250, 0.89, fc=F_GRAY, ec="#94a3b8", lw=0.7, ls="--", zorder=1)
    ax1.text(0.865, 0.905, "Receiver GPU (Decode)", fontsize=6.1, fontweight="bold", color=C_INK, ha="center", va="center")

    # Stage 1
    rect(ax1, 0.028, 0.48, 0.195, 0.37, fc="white", ec=C_BLUE, lw=0.85, zorder=3)
    ax1.text(0.1255, 0.80, "1. Fused INT4", fontsize=6.5, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=4)
    ax1.text(0.1255, 0.655, "1-pass Triton\nkernel packs\n64 B → 20 B\nin registers", fontsize=5.8, color=C_INK, ha="center", va="center", linespacing=1.22, zorder=4)
    ax1.text(0.1255, 0.515, "0 MiB extra RAM", fontsize=5.6, style="italic", color=C_SLATE, ha="center", va="center", zorder=4)

    arr(ax1, 0.228, 0.665, 0.252, 0.665, color=C_INK, lw=1.0, zorder=5)

    # Stage 2
    rect(ax1, 0.256, 0.48, 0.190, 0.37, fc="white", ec=C_PLUM, lw=0.85, zorder=3)
    ax1.text(0.351, 0.80, "2. Pinned Ring", fontsize=6.5, fontweight="bold", color=C_PLUM, ha="center", va="center", zorder=4)
    for k in range(3):
        sy = 0.70 - k * 0.068
        rect(ax1, 0.272, sy, 0.158, 0.048, fc=F_PLUM, ec=C_PLUM, lw=0.55, zorder=4)
        ax1.text(0.351, sy + 0.024, f"Slot {k} (20 MiB)", fontsize=5.5, color=C_INK, ha="center", va="center", zorder=5)
    ax1.text(0.351, 0.515, "59.5 MiB · 0 ms reg", fontsize=5.5, style="italic", color=C_SLATE, ha="center", va="center", zorder=4)

    # Dual-lane hook inside GPU 1
    rect(ax1, 0.028, 0.09, 0.418, 0.31, fc="white", ec="#475569", lw=0.75, zorder=3)
    ax1.text(0.237, 0.352, "Dual-lane prefill hook (no model edits)", fontsize=5.55, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
    ax1.text(0.048, 0.260, "Stream 0 (Model):", fontsize=5.6, color=C_BLUE, va="center", zorder=4)
    for k, lb in enumerate(["L1", "L2", "L3"]):
        lx = 0.235 + k * 0.068
        rect(ax1, lx, 0.232, 0.056, 0.054, fc=F_BLUE, ec=C_BLUE, lw=0.55, zorder=4)
        ax1.text(lx + 0.028, 0.259, lb, fontsize=5.6, color=C_INK, ha="center", va="center", zorder=5)
    ax1.text(0.048, 0.155, "Stream 1 (Async):", fontsize=5.6, color=C_TERRA, va="center", zorder=4)
    for k, lb in enumerate(["L1", "L2"]):
        lx = 0.270 + k * 0.068
        rect(ax1, lx, 0.127, 0.056, 0.054, fc=F_TERRA, ec=C_TERRA, lw=0.55, zorder=4)
        ax1.text(lx + 0.028, 0.154, lb, fontsize=5.6, color=C_INK, ha="center", va="center", zorder=5)

    # Stage 3 RDMA
    arr(ax1, 0.452, 0.665, 0.494, 0.665, color=C_INK, lw=1.1, zorder=5)
    rect(ax1, 0.498, 0.34, 0.206, 0.51, fc=F_TERRA, ec=C_TERRA, lw=0.85, zorder=3)
    ax1.text(0.601, 0.80, "3. Layer Stream", fontsize=6.4, fontweight="bold", color=C_TERRA, ha="center", va="center", zorder=4)
    ax1.text(0.601, 0.635, "Direct GPU-to-GPU\nRDMA Write + IMM\n(CPU bypassed)\n\n1.28 ms/layer vs.\n15.1 ms prefill", fontsize=5.65, color=C_INK, ha="center", va="center", linespacing=1.24, zorder=4)
    ax1.text(0.601, 0.39, "0.61 ms exposed", fontsize=5.85, fontweight="bold", color=C_TERRA, ha="center", va="center", zorder=4)

    # Stage 4 Receiver
    arr(ax1, 0.710, 0.665, 0.754, 0.665, color=C_INK, lw=1.1, zorder=5)
    rect(ax1, 0.758, 0.12, 0.214, 0.73, fc="white", ec=C_TEAL, lw=0.85, zorder=3)
    ax1.text(0.865, 0.80, "4. Zero-Clone", fontsize=6.4, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=4)
    rect(ax1, 0.775, 0.62, 0.180, 0.12, fc=F_TERRA, ec=C_TERRA, lw=0.6, zorder=4)
    ax1.text(0.865, 0.68, "60 MiB ring\n+ IMM counter", fontsize=5.5, color=C_INK, ha="center", va="center", zorder=5)
    arr(ax1, 0.865, 0.615, 0.865, 0.558, color=C_INK, lw=0.95, zorder=5)
    rect(ax1, 0.775, 0.38, 0.180, 0.17, fc=F_TEAL, ec=C_TEAL, lw=0.65, zorder=4)
    ax1.text(0.865, 0.465, "In-place unpack\nto live BF16\nDynamicCache", fontsize=5.5, color=C_INK, ha="center", va="center", zorder=5)
    arr(ax1, 0.865, 0.375, 0.865, 0.315, color=C_INK, lw=0.95, zorder=5)
    rect(ax1, 0.775, 0.165, 0.180, 0.14, fc=F_GRAY, ec=C_INK, lw=0.75, zorder=4)
    ax1.text(0.865, 0.235, "Pointer handoff\n(0.02 ms)", fontsize=5.5, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # --- Panel (b): Asymmetric Group-32 Packing ---
    ax2 = fig.add_axes([0.635, 0.03, 0.355, 0.86])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.set_title("(b) Asymmetric group-32 packing", loc="left", color=C_INK, pad=5)

    rect(ax2, 0.01, 0.46, 0.98, 0.48, fc="white", ec="#94a3b8", lw=0.7)
    ax2.text(0.05, 0.89, "Keys (K): group vertically along tokens", fontsize=6.2, fontweight="bold", color=C_INK, va="center")
    mat_vals = [["0.12", "0.35", "+48.2", "-0.18"], ["0.15", "0.28", "+46.9", "-0.22"], ["0.11", "0.31", "+47.5", "-0.19"]]
    gx, gy, cw, ch = 0.08, 0.56, 0.20, 0.088
    for r in range(3):
        for c in range(4):
            fc = F_RED if c == 2 else F_BLUE
            ec = C_RED if c == 2 else "#93c5fd"
            rect(ax2, gx + c * cw, gy + (2 - r) * ch, cw - 0.01, ch - 0.01, fc=fc, ec=ec, lw=0.6, zorder=3)
            ax2.text(gx + c * cw + (cw - 0.01) / 2, gy + (2 - r) * ch + (ch - 0.01) / 2, mat_vals[r][c],
                     fontsize=5.8, color=C_RED if c == 2 else C_INK, ha="center", va="center", zorder=4)
    rect(ax2, gx - 0.006, gy - 0.006, cw + 0.002, 3 * ch + 0.002, fc="none", ec=C_TEAL, lw=1.35, zorder=5)
    rect(ax2, gx + 2 * cw - 0.006, gy - 0.006, cw + 0.002, 3 * ch + 0.002, fc="none", ec=C_RED, lw=1.35, zorder=5)
    ax2.text(0.50, 0.505, "Isolates persistent outlier column (+48);\nValues (V) stay smooth, grouped by channel.",
             fontsize=5.5, style="italic", color=C_SLATE, ha="center", va="center", linespacing=1.22)

    rect(ax2, 0.01, 0.05, 0.98, 0.35, fc=F_GRAY, ec="#475569", lw=0.75)
    ax2.text(0.05, 0.345, "32 BF16 values (64 B) → 20 B wire layout:", fontsize=6.1, fontweight="bold", color=C_INK, va="center")
    rect(ax2, 0.05, 0.185, 0.59, 0.11, fc=F_TERRA, ec=C_TERRA, lw=0.75)
    ax2.text(0.345, 0.240, "16 B: 32 × 4-bit codes (2/byte)", fontsize=5.6, color=C_INK, ha="center", va="center")
    rect(ax2, 0.66, 0.185, 0.29, 0.11, fc=F_BLUE, ec=C_BLUE, lw=0.75)
    ax2.text(0.805, 0.240, "4 B: min, step", fontsize=5.6, color=C_INK, ha="center", va="center")
    ax2.text(0.50, 0.11, "Asymmetric [min, max] uses all 16 levels (−68.7%)", fontsize=5.7, color=C_TEAL, ha="center", va="center")

    fig.savefig(OUT_DIR / "fig2_bonsai_architecture.png")
    plt.close(fig)
    print("SAVED fig2_bonsai_architecture.png")


# ==============================================================================
# FIG 3: (a) REAL 300-PROMPT EMPIRICAL CDF AT 16K + (b) 16K PHASE DECOMPOSITION
# ==============================================================================
def make_fig3() -> None:
    v3 = json.loads(V3_PATH.read_text())
    b3 = json.loads(B3_STREAM_PATH.read_text())
    orig_16k = load_16k_samples(RAW_ORIG_DIR)
    new_16k = load_16k_samples(RAW_NEW_DIR)

    ctx_map = {(r["context_tokens"], r["condition"], r["precision"]): r for r in v3["bundle2"]["context_summary"]}
    abl16 = {(r["arm"], r["precision"]): r for r in v3["bundle2"]["ablation_summary"] if r["context_tokens"] == 16384}
    t3b_16k = next(
        r for r in b3["rows"]
        if r["context_tokens"] == 16384 and r["bandwidth_regime"] == "line_rate_400g"
        and r["precision"] == "int4" and r["mode"] == "tier3b_prefill_overlap" and r["layers_per_chunk"] == 1
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.60), gridspec_kw={"width_ratios": [1.05, 1.12]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.19, wspace=0.42)

    # --- Panel (a): Real 300-prompt empirical CDF at 16K ---
    cdf_specs = [
        ("Bonsai INT4 (32.9/34.0)", new_16k["int4"],  C_TEAL,  "-",  1.6),
        ("Bonsai INT8 (38.0/39.2)", new_16k["int8"],  C_BLUE,  "--", 1.4),
        ("Opt. BF16 (56.9/58.3)",   new_16k["bf16"],  C_SLATE, "-.", 1.4),
        ("PyTorch BF16 (81.9/102)", orig_16k["bf16"], C_GRAY,  ":",  1.3),
        ("PyTorch INT4 (145/171)",  orig_16k["int4"], C_RED,   "-",  1.4),
    ]
    for lbl, arr_ms, col, ls, lw in cdf_specs:
        y = np.arange(1, len(arr_ms) + 1) / len(arr_ms)
        ax1.step(arr_ms, y, where="post", color=col, ls=ls, lw=lw, label=lbl, zorder=4)

    ax1.axhline(0.95, color="#64748b", ls=":", lw=0.7, zorder=2)
    ax1.text(247, 0.905, "p95", fontsize=6.3, color="#64748b", ha="right")
    ax1.set_xlim(20, 250)
    ax1.set_ylim(0, 1.03)
    ax1.set_xticks([25, 75, 125, 175, 225])
    ax1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_xlabel("16K Handoff Latency (ms)")
    ax1.set_ylabel("Empirical CDF (n = 300)")
    ax1.set_title("(a) 16K Handoff CDF (p50 / p95 ms)", loc="left", color=C_INK, pad=5)
    style_ax(ax1, "both")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, borderpad=0.22, handlelength=1.4, fontsize=5.3)

    # --- Panel (b): Clean 16K phase decomposition ---
    py4 = abl16[("pytorch_ref", "int4")]
    bf16 = ctx_map[(16384, "transfer", "bf16")]
    int4 = ctx_map[(16384, "transfer", "int4")]

    rows = [
        ("PyTorch INT4", py4["encode_p50_ms"], py4["src_reg_p50_ms"] + py4["sink_reg_p50_ms"],
         py4["rdma_p50_ms"], py4["decode_p50_ms"], py4["clone_p50_ms"],
         max(0.0, py4["handoff_p50_ms"] - (py4["encode_p50_ms"] + py4["src_reg_p50_ms"] + py4["sink_reg_p50_ms"] + py4["rdma_p50_ms"] + py4["decode_p50_ms"]))),
        ("Opt. BF16", bf16["encode_p50_ms"], 0.0, bf16["rdma_write_p50_ms"], bf16["decode_p50_ms"],
         bf16["clone_p50_ms"], max(0.0, bf16["new_p50_ms"] - (bf16["encode_p50_ms"] + bf16["rdma_write_p50_ms"] + bf16["decode_p50_ms"]))),
        ("Bonsai INT4\n(Seq)", int4["encode_p50_ms"], 0.0, int4["rdma_write_p50_ms"], int4["decode_p50_ms"],
         int4["clone_p50_ms"], max(0.0, int4["new_p50_ms"] - (int4["encode_p50_ms"] + int4["rdma_write_p50_ms"] + int4["decode_p50_ms"]))),
        ("Bonsai INT4\n(Streamed)", 0.0, 0.0, t3b_16k["exposed_handoff_ms"], 0.0, 0.0, 0.0),
    ]
    yy = np.arange(len(rows))[::-1]
    seg_names = ["Encode", "OS Reg", "RDMA", "Unpack", "Clone", "Ctrl"]
    seg_cols = [C_BLUE, C_PLUM, C_TERRA, C_TEAL, C_RED, C_GRAY]
    left = np.zeros(len(rows))
    for si, (sn, sc) in enumerate(zip(seg_names, seg_cols)):
        vals = np.array([r[si + 1] for r in rows])
        ax2.barh(yy, vals, left=left, height=0.52, color=sc, edgecolor="white", lw=0.45, label=sn, zorder=3)
        left += vals

    for yi, tot in zip(yy, left):
        lbl = f"{tot:.2f} ms" if yi == 0 else f"{tot:.1f} ms"
        ax2.text(tot + 2.5, yi, lbl, fontsize=6.6, color=C_INK, va="center")

    ax2.set_yticks(yy)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_xlim(0, 195)
    ax2.set_xlabel("Exposed Handoff Time to Live Cache (ms)")
    ax2.set_title("(b) 16K Critical-Path Breakdown", loc="left", color=C_INK, pad=5)
    style_ax(ax2, "x")
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.25, fontsize=6.1)

    fig.savefig(OUT_DIR / "fig3_handoff_and_ablation.png")
    plt.close(fig)
    print("SAVED fig3_handoff_and_ablation.png")


# ==============================================================================
# FIG 4: (a) TRUE-TO-SCALE TIMELINE + (b) 32K CONGESTION RESILIENCE
# ==============================================================================
def make_fig4() -> None:
    v3 = json.loads(V3_PATH.read_text())
    b3 = json.loads(B3_STREAM_PATH.read_text())
    int4_900 = next(r for r in v3["bundle2"]["context_summary"] if r["context_tokens"] == 16384 and r["condition"] == "transfer" and r["precision"] == "int4")

    def get_b3(ctx, prec, mode, lpc, regime):
        return next(
            r for r in b3["rows"]
            if r["context_tokens"] == ctx and r["precision"] == prec and r["mode"] == mode
            and r["layers_per_chunk"] == lpc and r["bandwidth_regime"] == regime
        )

    s_bf16 = get_b3(16384, "bf16", "sequential", 36, "line_rate_400g")
    s_int4 = get_b3(16384, "int4", "sequential", 36, "line_rate_400g")
    t3a1 = get_b3(16384, "int4", "tier3a_pipeline", 1, "line_rate_400g")
    t3b1 = get_b3(16384, "int4", "tier3b_prefill_overlap", 1, "line_rate_400g")
    prefill_ms = float(b3["prefill_baselines_ms"]["16384"])
    ppl_l = prefill_ms / 36.0
    enc_l = t3a1["encode_ms"] / 36.0
    rdma_l = int4_900["rdma_write_p50_ms"] / 36.0
    dec_l = t3b1["decode_ms"] / 36.0
    t_start = prefill_ms - 3 * ppl_l

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.11, right=0.935, top=0.87, bottom=0.20, wspace=0.33)

    # --- Panel (a): True-to-scale timeline (no cartoon bubbles or '!') ---
    ax1.axvline(prefill_ms, color="#333333", ls="--", lw=0.8, zorder=2)
    ax1.text(prefill_ms + 1.0, 3.10, f"Prefill ends ({prefill_ms:.0f} ms)", fontsize=6.3, style="italic", color="#333333", va="top")

    def draw_tail(yc, h=0.40):
        for i, lb in enumerate(["L34", "L35", "L36"]):
            lx = t_start + i * ppl_l
            ax1.barh(yc, ppl_l - 0.35, left=lx, height=h, color="#e2e8f0", edgecolor="#64748b", lw=0.6, zorder=3)
            ax1.text(lx + ppl_l / 2, yc, lb, fontsize=6.1, color=C_INK, ha="center", va="center", zorder=4)

    draw_tail(2.58, 0.42)
    ax1.barh(2.58, s_bf16["exposed_handoff_ms"], left=prefill_ms, height=0.42, color="#bfdbfe", edgecolor=C_BLUE, lw=0.65, zorder=3)
    ax1.text(prefill_ms + s_bf16["exposed_handoff_ms"] / 2, 2.58, f"+{s_bf16['exposed_handoff_ms']:.1f} ms BF16", fontsize=6.3, color=C_INK, ha="center", va="center", zorder=4)

    draw_tail(1.68, 0.42)
    xc = prefill_ms
    for dur, col in [(s_int4["encode_ms"], C_BLUE), (int4_900["rdma_write_p50_ms"], C_TERRA), (s_int4["decode_ms"], C_TEAL)]:
        ax1.barh(1.68, dur, left=xc, height=0.42, color=col, edgecolor="white", lw=0.45, zorder=3)
        xc += dur
    ax1.text(s_int4["total_e2e_ms"] + 1.5, 1.68, f"+{s_int4['exposed_handoff_ms']:.1f} ms", fontsize=6.4, color=C_INK, va="center")

    draw_tail(0.76, 0.34)
    for i in range(3):
        td = t_start + (i + 1) * ppl_l
        if i < 2:
            ax1.barh(0.32, enc_l, left=td, height=0.26, color=C_BLUE, zorder=4)
            ax1.barh(0.32, rdma_l, left=td + enc_l, height=0.26, color=C_TERRA, zorder=4)
            ax1.barh(0.32, dec_l, left=td + enc_l + rdma_l, height=0.26, color=C_TEAL, zorder=4)
        else:
            ax1.barh(0.32, t3b1["exposed_handoff_ms"], left=prefill_ms, height=0.26, color=C_TEAL, edgecolor=C_INK, lw=0.45, zorder=4)

    ax1.annotate("1.28 ms/layer\n(hidden in 15.1 ms)", xy=(t_start + ppl_l + 0.6, 0.19), xytext=(526, -0.22),
                 fontsize=6.1, color=C_TERRA, ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_TERRA, lw=0.75))
    ax1.annotate(f"+{t3b1['exposed_handoff_ms']:.2f} ms exposed", xy=(prefill_ms + 0.5, 0.32), xytext=(576, 0.52),
                 fontsize=6.5, color=C_TEAL, ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))

    ax1.set_yticks([0.54, 1.68, 2.58])
    ax1.set_yticklabels(["Streamed\nINT4", "Sequential\nINT4", "Sequential\nBF16"])
    ax1.set_xlim(t_start - 1.5, 608)
    ax1.set_ylim(-0.48, 3.20)
    ax1.set_xticks([500, 520, 540, 560, 580, 600])
    ax1.set_xlabel("Wall-clock time since prompt arrival (ms)")
    ax1.set_title("(a) 16K prefill-overlap timeline (L34–L36)", loc="left", color=C_INK, pad=5)
    style_ax(ax1, "x")

    # --- Panel (b): 32K congestion resilience ---
    regimes = ["line_rate_400g", "emulated_100g", "emulated_50g", "emulated_25g"]
    xi = np.arange(len(regimes))
    bf16_seq = [get_b3(32768, "bf16", "sequential", 36, r)["exposed_handoff_ms"] for r in regimes]
    int4_seq = [get_b3(32768, "int4", "sequential", 36, r)["exposed_handoff_ms"] for r in regimes]
    bf16_stm = [get_b3(32768, "bf16", "tier3b_prefill_overlap", 6, r)["exposed_handoff_ms"] for r in regimes]
    int4_stm = [get_b3(32768, "int4", "tier3b_prefill_overlap", 6, r)["exposed_handoff_ms"] for r in regimes]

    ax2.plot(xi, bf16_seq, "-o", color=C_RED, lw=1.4, ms=3.8, mfc="white", mew=1.0, label="BF16 sequential")
    ax2.plot(xi, int4_seq, "--s", color=C_SLATE, lw=1.3, ms=3.6, mfc="white", mew=1.0, label="INT4 sequential")
    ax2.plot(xi, bf16_stm, "-.^", color=C_BLUE, lw=1.3, ms=3.8, mfc="white", mew=1.0, label="BF16 streamed")
    ax2.plot(xi, int4_stm, "-D", color=C_TEAL, lw=1.6, ms=4.0, label="Bonsai INT4 streamed")

    ax2.text(3.08, bf16_seq[-1], f"{bf16_seq[-1]:,.0f} ms", fontsize=6.4, color=C_RED, va="center")
    ax2.text(3.08, int4_seq[-1], f"{int4_seq[-1]:.0f} ms", fontsize=6.4, color=C_SLATE, va="center")
    ax2.text(3.08, bf16_stm[-1], f"{bf16_stm[-1]:.1f} ms", fontsize=6.4, color=C_BLUE, va="center")
    ax2.text(3.08, int4_stm[-1], f"{int4_stm[-1]:.1f} ms", fontsize=6.5, fontweight="bold", color=C_TEAL, va="center")

    ax2.set_yscale("log")
    ax2.set_xlim(-0.2, 3.68)
    ax2.set_ylim(2.5, 6500)
    ax2.set_xticks(xi)
    ax2.set_xticklabels(["400G", "100G", "50G", "25G"])
    ax2.set_yticks([5, 10, 50, 100, 500, 1500])
    ax2.set_yticklabels(["5", "10", "50", "100", "500", "1.5k"])
    ax2.minorticks_off()
    ax2.set_xlabel("Effective link rate (emulated ≤100G)")
    ax2.set_ylabel("32K exposed wait (ms, log)")
    ax2.set_title("(b) 32K handoff under bandwidth limits", loc="left", color=C_INK, pad=5)
    style_ax(ax2, "both")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, borderpad=0.22, columnspacing=0.8, handlelength=1.6, fontsize=5.7)

    fig.savefig(OUT_DIR / "fig4_streaming_timeline_and_bw.png")
    plt.close(fig)
    print("SAVED fig4_streaming_timeline_and_bw.png")


# ==============================================================================
# FIG 5: (a) HARD 16K-64K ACCURACY + (b) 8K FLUENCY vs. 16K SPEED PARETO
# ==============================================================================
def make_fig5() -> None:
    v3 = json.loads(V3_PATH.read_text())
    st = json.loads(B1_STRESS_PATH.read_text())
    ppl = json.loads(B1_PPL_PATH.read_text())
    b3 = json.loads(B3_STREAM_PATH.read_text())

    st_map = {(r["context_tokens"], r["task"], r["condition"]): r["target_recovery_pct"] for r in st["summary"]}
    tasks = [
        (16384, "fwe", "16K\nfwe"), (16384, "vt", "16K\nvt"), (16384, "niah_multikey_3", "16K\nmk3"),
        (32768, "vt", "32K\nvt"), (32768, "niah_multikey_3", "32K\nmk3"), (65536, "niah_multikey_1", "64K\nmk1"),
    ]
    bf16_acc = [st_map[(c, t, "bf16")] for c, t, _ in tasks]
    int4_acc = [st_map[(c, t, "int4")] for c, t, _ in tasks]

    ctx16 = {(r["condition"], r["precision"]): r for r in v3["bundle2"]["context_summary"] if r["context_tokens"] == 16384}
    t_refill = ctx16[("text_refill", "bf16")]["new_p50_ms"]
    t_opt16 = ctx16[("transfer", "bf16")]["new_p50_ms"]
    t_b8 = ctx16[("transfer", "int8")]["new_p50_ms"]
    t_b4_seq = ctx16[("transfer", "int4")]["new_p50_ms"]
    t_b4_stm = next(
        r["exposed_handoff_ms"] for r in b3["rows"]
        if r["context_tokens"] == 16384 and r["bandwidth_regime"] == "line_rate_400g"
        and r["precision"] == "int4" and r["mode"] == "tier3b_prefill_overlap" and r["layers_per_chunk"] == 1
    )
    ppl8k = {r["precision"]: r["top1_agree"] * 100.0 for r in ppl["handoff_ppl"] if r["seqlen"] == 8192}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(left=0.095, right=0.985, top=0.87, bottom=0.20, wspace=0.29)

    x = np.arange(len(tasks))
    w = 0.34
    b1 = ax1.bar(x - w / 2, bf16_acc, w, color="#94a3b8", edgecolor="#334155", lw=0.6, hatch="///", label="Uncompressed BF16", zorder=3)
    b2 = ax1.bar(x + w / 2, int4_acc, w, color=C_TEAL, edgecolor="#134e4a", lw=0.6, label="Bonsai INT4 (−68.7%)", zorder=3)
    for bars, col, dx in [(b1, C_SLATE, -0.025), (b2, C_TEAL, 0.025)]:
        for bar in bars:
            h = bar.get_height()
            if h < 100:
                ax1.text(bar.get_x() + bar.get_width() / 2 + dx, h + 0.55, f"{h:.1f}", fontsize=5.1, color=col, ha="center", va="bottom")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, _, lb in tasks], fontsize=6.9)
    ax1.set_ylim(80, 105.5)
    ax1.set_yticks([80, 85, 90, 95, 100])
    ax1.set_yticklabels(["80%", "85%", "90%", "95%", "100%"])
    ax1.set_ylabel("Target recovery rate")
    ax1.set_title("(a) Hard 16K–64K accuracy (80–100%)", loc="left", color=C_INK, pad=5)
    style_ax(ax1, "y")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.25)

    # Panel (b): Clean scatter Pareto (NO pastel shaded zones!)
    pts = [
        (t_refill, ppl8k["bf16"], "x", 42, C_SLATE, "Re-read\n(546 ms)", (240, 80)),
        (t_opt16,  ppl8k["bf16"], "o", 38, C_SLATE, "Opt. BF16\n(56.9 ms)", (155, 93)),
        (t_b8,     ppl8k["int8"], "s", 36, C_BLUE,  "INT8\n(38.0 ms)", (145, 68)),
        (t_b4_seq, ppl8k["int4"], "D", 40, C_TEAL,  "INT4 seq\n(32.9 ms)", (6.5, 81)),
        (t_b4_stm, ppl8k["int4"], "*", 85, C_TERRA, "INT4 streamed\n(0.61 ms, 98.0%)", (3.4, 91)),
        (t_b4_seq, ppl8k["int4-pertoken"], "^", 38, "#92400e", "Per-token*\n(94.4%)", (14.5, 65)),
    ]
    for px, py, mk, sz, col, txt, (tx, ty) in pts:
        ax2.scatter([px], [py], marker=mk, s=sz, color=col, zorder=5)
        ax2.annotate(txt, xy=(px, py), xytext=(tx, ty), fontsize=6.1, color=col, ha="center", va="center",
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.7), zorder=6)

    ax2.scatter([t_b4_seq], [ppl8k["atom-kv4"]], marker="X", s=55, facecolor="white", edgecolor=C_RED, lw=1.3, zorder=5)
    ax2.annotate("Symmetric atom-kv4*\n(34.4%, +83.2 PPL)", xy=(t_b4_seq, ppl8k["atom-kv4"]), xytext=(200, 38),
                 fontsize=6.2, color=C_RED, ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8), zorder=6)

    ax2.set_xscale("log")
    ax2.set_xlim(0.35, 950)
    ax2.set_ylim(20, 106)
    ax2.set_xticks([0.5, 1, 5, 30, 100, 500])
    ax2.set_xticklabels(["0.5", "1", "5", "30", "100", "500"])
    ax2.set_yticks([20, 40, 60, 80, 100])
    ax2.set_yticklabels(["20%", "40%", "60%", "80%", "100%"])
    ax2.minorticks_off()
    ax2.set_xlabel("16K exposed wait time (ms, log)")
    ax2.set_ylabel("8K next-token agreement")
    ax2.set_title("(b) 8K fluency vs. 16K latency Pareto", loc="left", color=C_INK, pad=5)
    style_ax(ax2, "both")

    fig.savefig(OUT_DIR / "fig5_quality_pareto.png")
    plt.close(fig)
    print("SAVED fig5_quality_pareto.png")


# ==============================================================================
# FIG 6: (a) 8-GPU SWARM SCALING + (b) CLUSTER SERVING THROUGHPUT
# ==============================================================================
def make_fig6() -> None:
    sw = json.loads(B4_SWARM_PATH.read_text())

    def get_sw(k, strat, prec):
        return next(r for r in sw["swarm_rows"] if r["context_tokens"] == 16384 and r["K_subagents"] == k and r["strategy"] == strat and r["precision"] == prec)

    ks = [1, 2, 4, 7]
    indep = [get_sw(k, "independent_prefill", "bf16")["handoff_makespan_ms"] for k in ks]
    star_bf = [get_sw(k, "star_rdma", "bf16")["handoff_makespan_ms"] for k in ks]
    star_i4 = [get_sw(k, "star_rdma", "int4")["handoff_makespan_ms"] for k in ks]
    hier_i4 = [get_sw(k, "hierarchical_rdma_nvlink", "int4")["handoff_makespan_ms"] for k in ks]

    srv = {(r["topology"], r["policy"]): r for r in sw["serving_rows"]}
    topos = ["1P-1D", "2P-2D", "4P-4D"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.20, wspace=0.31)

    xi = np.arange(len(ks))
    ax1.plot(xi, indep, "-o", color=C_RED, lw=1.4, ms=3.8, mfc="white", mew=1.0, label="Indep. prefill (7.6 GPU-s)")
    ax1.plot(xi, star_bf, "--s", color=C_SLATE, lw=1.4, ms=3.6, mfc="white", mew=1.0, label="BF16 star (8.9 GiB IB)")
    ax1.plot(xi, star_i4, "-.^", color=C_BLUE, lw=1.3, ms=3.8, mfc="white", mew=1.0, label="INT4 star (2.8 GiB IB)")
    ax1.plot(xi, hier_i4, "-D", color=C_TEAL, lw=1.6, ms=4.0, label="INT4 2-level (0.69 GiB IB)")

    ax1.text(3.08, indep[-1], "1,255 ms", fontsize=6.3, color=C_RED, va="center")
    ax1.text(3.08, star_bf[-1], "354 ms", fontsize=6.3, color=C_SLATE, va="center")
    ax1.text(3.08, star_i4[-1], "132 ms", fontsize=6.3, color=C_BLUE, va="center")
    ax1.text(3.08, hier_i4[-1], "39.8 ms", fontsize=6.5, fontweight="bold", color=C_TEAL, va="center")

    ax1.set_yscale("log")
    ax1.set_xlim(-0.2, 3.72)
    ax1.set_ylim(18, 2800)
    ax1.set_xticks(xi)
    ax1.set_xticklabels(["K=1", "K=2", "K=4", "K=7\n(2 nodes)"])
    ax1.set_yticks([20, 40, 100, 300, 1000])
    ax1.set_yticklabels(["20", "40", "100", "300", "1k"])
    ax1.minorticks_off()
    ax1.set_xlabel("Subagents sharing 16K context (8× H200)")
    ax1.set_ylabel("Swarm makespan (ms, log)")
    ax1.set_title("(a) Multi-agent shared-context scaling", loc="left", color=C_INK, pad=5)
    style_ax(ax1, "both")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.95, borderpad=0.22, fontsize=5.8)

    xt = np.arange(len(topos))
    w = 0.20
    for idx, (pol, lbl, col, ht) in enumerate([
        ("bf16", "BF16", "#94a3b8", "///"), ("int8", "INT8", C_BLUE, ""),
        ("int4", "INT4", C_TEAL, ""), ("adaptive", "Adaptive", C_TERRA, ""),
    ]):
        vals = [srv[(t, pol)]["throughput_handoffs_per_sec"] for t in topos]
        bars = ax2.bar(xt + (idx - 1.5) * w, vals, w * 0.92, color=col, edgecolor="#333333", lw=0.5, hatch=ht, label=lbl, zorder=3)
        for bi, bar in enumerate(bars):
            if bi == 2 or pol in ("bf16", "adaptive"):
                ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{bar.get_height():.0f}",
                         fontsize=6.1, color=C_INK, ha="center", va="bottom")

    ax2.set_xticks(xt)
    ax2.set_xticklabels(["1P–1D\n(2 GPUs)", "2P–2D\n(4 GPUs)", "4P–4D\n(8 GPUs)"])
    ax2.set_ylim(0, 158)
    ax2.set_xlabel("Disaggregated serving topology")
    ax2.set_ylabel("Throughput (handoffs / s)")
    ax2.set_title("(b) Cluster serving throughput (16K)", loc="left", color=C_INK, pad=5)
    style_ax(ax2, "y")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.25, fontsize=6.2)

    fig.savefig(OUT_DIR / "fig6_swarm_and_serving.png")
    plt.close(fig)
    print("SAVED fig6_swarm_and_serving.png")


# ==============================================================================
# APPENDIX FIG A1: MINIMALIST MEMORY MAPS (STAGES 2 & 4)
# ==============================================================================
def make_figA1() -> None:
    fig = plt.figure(figsize=(7.2, 2.75))

    ax1 = fig.add_axes([0.01, 0.03, 0.48, 0.86])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    ax1.set_title("(a) Stage 2: sender GPU memory & NIC path", loc="left", color=C_INK, pad=5)

    rect(ax1, 0.01, 0.53, 0.98, 0.42, fc=F_GRAY, ec="#9ca3af", lw=0.65, ls="--")
    ax1.text(0.04, 0.89, "Before: per-request OS reg (4.6 ms; 171 ms p95)", fontsize=6.0, style="italic", color=C_RED, va="center")
    for i, (lb, sub) in enumerate([("GPU kernel", "malloc tmp"), ("CPU / OS", "ibv_reg_mr\npage lock"), ("400G NIC", "RDMA read\n+ free")]):
        bx = 0.04 + i * 0.32
        rect(ax1, bx, 0.58, 0.26, 0.24, fc="white", ec="#64748b", lw=0.65)
        ax1.text(bx + 0.13, 0.76, lb, fontsize=6.2, fontweight="bold", color=C_INK, ha="center", va="center")
        ax1.text(bx + 0.13, 0.65, sub, fontsize=5.8, color=C_SLATE, ha="center", va="center")
        if i < 2:
            arr(ax1, bx + 0.265, 0.70, bx + 0.315, 0.70, color="#64748b", lw=0.9)

    rect(ax1, 0.01, 0.05, 0.98, 0.43, fc="white", ec="#475569", lw=0.75)
    ax1.text(0.04, 0.42, "After: pinned 3-slot ring (59.5 MiB · 0.00 ms reg)", fontsize=6.0, style="italic", color=C_TEAL, va="center")
    rect(ax1, 0.04, 0.10, 0.23, 0.25, fc=F_BLUE, ec=C_BLUE, lw=0.7)
    ax1.text(0.155, 0.27, "Stage 1", fontsize=6.2, fontweight="bold", color=C_BLUE, ha="center", va="center")
    ax1.text(0.155, 0.17, "writes slot\n(i mod 3)", fontsize=5.7, color=C_INK, ha="center", va="center")
    arr(ax1, 0.275, 0.225, 0.325, 0.225, color=C_INK, lw=0.95)
    rect(ax1, 0.330, 0.10, 0.31, 0.25, fc=F_PLUM, ec=C_PLUM, lw=0.75)
    ax1.text(0.485, 0.27, "Pinned GPU ring", fontsize=6.2, fontweight="bold", color=C_PLUM, ha="center", va="center")
    ax1.text(0.485, 0.17, "Slot 0 | Slot 1 | Slot 2\n(pinned once at boot)", fontsize=5.5, color=C_INK, ha="center", va="center")
    arr(ax1, 0.645, 0.225, 0.695, 0.225, color=C_INK, lw=0.95)
    rect(ax1, 0.700, 0.10, 0.26, 0.25, fc=F_TEAL, ec=C_TEAL, lw=0.75)
    ax1.text(0.830, 0.27, "400G NIC DMA", fontsize=6.1, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax1.text(0.830, 0.17, "GPU → fiber\n(CPU bypassed)", fontsize=5.7, color=C_INK, ha="center", va="center")

    ax2 = fig.add_axes([0.51, 0.03, 0.48, 0.86])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.set_title("(b) Stage 4: receiver GPU 2 memory & handoff", loc="left", color=C_INK, pad=5)

    rect(ax2, 0.01, 0.53, 0.98, 0.42, fc=F_GRAY, ec="#9ca3af", lw=0.65, ls="--")
    ax2.text(0.04, 0.89, "Before: 3 copies (5.3 GiB peak RAM · 49.3 ms)", fontsize=6.0, style="italic", color=C_RED, va="center")
    for i, (lb, sub) in enumerate([("Wire buf", "0.7 GiB"), ("Temp cache", "2.2 GiB\n(38.8 ms)"), ("Live cache", "2.2 GiB\n(+10.5 ms clone)")]):
        bx = 0.04 + i * 0.32
        rect(ax2, bx, 0.58, 0.26, 0.24, fc="white", ec="#64748b", lw=0.65)
        ax2.text(bx + 0.13, 0.76, lb, fontsize=6.2, fontweight="bold", color=C_INK, ha="center", va="center")
        ax2.text(bx + 0.13, 0.65, sub, fontsize=5.7, color=C_SLATE, ha="center", va="center")
        if i < 2:
            arr(ax2, bx + 0.265, 0.70, bx + 0.315, 0.70, color="#64748b", lw=0.9)

    rect(ax2, 0.01, 0.05, 0.98, 0.43, fc="white", ec="#475569", lw=0.75)
    ax2.text(0.04, 0.42, "After: in-place unpack + ptr handoff (2.2 GiB · 4.3 ms)", fontsize=5.9, style="italic", color=C_TEAL, va="center")
    rect(ax2, 0.04, 0.10, 0.23, 0.25, fc=F_TERRA, ec=C_TERRA, lw=0.7)
    ax2.text(0.155, 0.27, "Arrival ring", fontsize=6.1, fontweight="bold", color=C_TERRA, ha="center", va="center")
    ax2.text(0.155, 0.17, "59.5 MiB\n+ IMM tag", fontsize=5.7, color=C_INK, ha="center", va="center")
    arr(ax2, 0.275, 0.225, 0.325, 0.225, color=C_INK, lw=0.95)
    rect(ax2, 0.330, 0.10, 0.32, 0.25, fc=F_TEAL, ec=C_TEAL, lw=0.75)
    ax2.text(0.490, 0.27, "Live BF16 cache", fontsize=6.2, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax2.text(0.490, 0.17, "2.2 GiB (written\nin-place, 4.3 ms)", fontsize=5.6, color=C_INK, ha="center", va="center")
    arr(ax2, 0.655, 0.225, 0.705, 0.225, color=C_INK, lw=0.95)
    rect(ax2, 0.710, 0.10, 0.25, 0.25, fc=F_GRAY, ec=C_INK, lw=0.8)
    ax2.text(0.835, 0.27, "Decode loop", fontsize=6.1, fontweight="bold", color=C_INK, ha="center", va="center")
    ax2.text(0.835, 0.17, "consume=True\n(0.02 ms ptr)", fontsize=5.6, color=C_SLATE, ha="center", va="center")

    fig.savefig(OUT_DIR / "figA1_memory_maps.png")
    plt.close(fig)
    print("SAVED figA1_memory_maps.png")


# ==============================================================================
# APPENDIX FIG A2: HARD 16K 5-CONDITION BREAKDOWN + STAGING RING MEMORY
# ==============================================================================
def make_figA2() -> None:
    st = json.loads(B1_STRESS_PATH.read_text())
    b3 = json.loads(B3_STREAM_PATH.read_text())
    by_tc = {(r["task"], r["condition"]): r for r in st["summary"] if r["context_tokens"] == 16384}

    def get_ring(prec, mode, lpc):
        return next(
            r["sender_ring_mib"] for r in b3["rows"]
            if r["context_tokens"] == 16384 and r["bandwidth_regime"] == "line_rate_400g"
            and r["precision"] == prec and r["mode"] == mode and r["layers_per_chunk"] == lpc
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.45), gridspec_kw={"width_ratios": [1.30, 0.95]})
    fig.subplots_adjust(left=0.095, right=0.985, top=0.87, bottom=0.22, wspace=0.45)

    tasks = [("fwe", "fwe"), ("niah_multikey_3", "mk3"), ("vt", "vt"), ("niah_multikey_2", "mk2"), ("niah_multivalue", "mv")]
    conds = [
        ("bf16", "BF16", "#94a3b8", "///"), ("int8", "INT8", C_BLUE, ""), ("int4", "INT4", C_TEAL, ""),
        ("mixed_top6", "Mix-Top6", C_PLUM, ""), ("int4_recv_first_tok", "Recv-Tok1", C_TERRA, ""),
    ]
    x = np.arange(len(tasks))
    bw = 0.155
    for ci, (ck, cl, col, ht) in enumerate(conds):
        vals = [by_tc[(t, ck)]["target_recovery_pct"] for t, _ in tasks]
        ax1.bar(x + (ci - 2) * bw, vals, width=bw * 0.9, color=col, edgecolor="#333333", lw=0.4, hatch=ht, label=cl, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in tasks])
    ax1.set_ylim(86, 107.5)
    ax1.set_yticks([88, 92, 96, 100])
    ax1.set_yticklabels(["88%", "92%", "96%", "100%"])
    ax1.set_xlabel("Hard 16K RULER task (n = 20 prompts / task)")
    ax1.set_ylabel("Target recovery (%)")
    ax1.set_title("(a) Hard 16K breakdown across 5 conditions", loc="left", color=C_INK, pad=5)
    style_ax(ax1, "y")
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#cccccc", borderpad=0.2, fontsize=5.9)

    buf_labels = ["BF16 seq\n(36 L/ch)", "INT4 seq\n(36 L/ch)", "INT4 ring\n(6 L/ch)", "BF16 ring\n(1 L/ch)", "INT4 ring\n(1 L/ch)"]
    buf_vals = [
        get_ring("bf16", "sequential", 36), get_ring("int4", "sequential", 36),
        get_ring("int4", "tier3b_prefill_overlap", 6), get_ring("bf16", "tier3b_prefill_overlap", 1),
        get_ring("int4", "tier3b_prefill_overlap", 1),
    ]
    buf_cols = [C_RED, C_SLATE, C_BLUE, "#93c5fd", C_TEAL]
    yy = np.arange(len(buf_labels))[::-1]
    ax2.barh(yy, buf_vals, height=0.52, color=buf_cols, edgecolor="#333333", lw=0.5, zorder=3)
    for yi, v, c in zip(yy, buf_vals, buf_cols):
        extra = " (38.4×)" if yi == 0 else ""
        ax2.text(v + 45, yi, f"{v:,.0f} MiB{extra}", fontsize=6.3, color=C_INK, va="center")
    ax2.set_yticks(yy)
    ax2.set_yticklabels(buf_labels, fontsize=6.9)
    ax2.set_xlim(0, 3250)
    ax2.set_xticks([0, 1000, 2000, 3000])
    ax2.set_xticklabels(["0", "1k", "2k", "3k"])
    ax2.set_xlabel("16K sender staging buffer (MiB)")
    ax2.set_title("(b) GPU network staging memory", loc="left", color=C_INK, pad=5)
    style_ax(ax2, "x")

    fig.savefig(OUT_DIR / "figA2_hard16k_and_ring.png")
    plt.close(fig)
    print("SAVED figA2_hard16k_and_ring.png")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_figA1()
    make_figA2()


if __name__ == "__main__":
    main()
