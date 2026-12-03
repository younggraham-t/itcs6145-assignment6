#!/usr/bin/env python3
"""
plot_sweep.py — Parse and visualize N-body CUDA sweep output (.out or sweep_*.log).

Examples:
    # Use individual sweep_*.log files in results/
    vis_tools/bin/python vis_tools/plot_sweep.py results/sweep_*.log

    # Mix an older .out log with newer sweep_opt_T*.log runs (later files override)
    vis_tools/bin/python vis_tools/plot_sweep.py results/nbody-26560.out results/sweep_opt_T*.log

    # Plot only opt sweep logs
    vis_tools/bin/python vis_tools/plot_sweep.py results/sweep_opt_T*.log --gpu "GTX 1080 Ti"
"""

import argparse
import glob
import os
import re
import sys


VARIANT_ORDER = ["nbody-cuda-v1", "nbody-cuda-v2", "nbody-opt"]
VARIANT_LABELS = {
    "nbody-cuda-v1": "v1 (Naive)",
    "nbody-cuda-v2": "v2 (Tiled)",
    "nbody-opt": "opt (Symmetry)",
}
VARIANT_COLORS = {
    "nbody-cuda-v1": "#e05a47",
    "nbody-cuda-v2": "#2b7bba",
    "nbody-opt": "#2ca02c",
}


def _extract_block_record(block: str, variant=None, param_type=None, param_val=None):
    """Extract metrics from a single run's text block."""
    def _extract(pattern, cast=float, default=None):
        found = re.search(pattern, block)
        return cast(found.group(1)) if found else default

    if variant is None:
        m_var = re.search(r"Performance Summary\s*[—-]+\s*(nbody-[\w-]+)", block)
        if m_var:
            variant = m_var.group(1)

    if param_val is None:
        m_blk = re.search(r"Block size\s*:\s*(\d+)", block)
        m_tile = re.search(r"Tile size \(T\)\s*:\s*(\d+)", block)
        if m_blk:
            param_type, param_val = "BLOCK", int(m_blk.group(1))
        elif m_tile:
            param_type, param_val = "TILE", int(m_tile.group(1))

    gpu_ms = _extract(r"Total GPU time\s*:\s*([\d.]+)\s*ms")
    if gpu_ms is None or variant is None or param_val is None:
        return None

    wall_ms = _extract(r"Total Wall-clock time\s*:\s*([\d.]+)\s*ms")
    step_ms = _extract(r"Avg time per step\s*:\s*([\d.]+)\s*ms")
    pairs_s = _extract(r"Interaction Rate\s*:\s*([\d.]+)\s*billion pairs/sec")
    gflops = _extract(r"Performance\s*:\s*([\d.]+)\s*GFLOP/s")
    err_pct = _extract(r"Relative Energy Error\s*:\s*([\d.]+)%")
    n_part = _extract(r"Particles \(N\)\s*:\s*(\d+)", int)
    steps = _extract(r"Timesteps\s*:\s*(\d+)", int)
    frames = _extract(r"Frames saved to file\s*:\s*(\d+)", int, 0)

    return {
        "variant": variant,
        "param_type": param_type,
        "size": param_val,
        "N": n_part,
        "steps": steps,
        "gpu_s": gpu_ms / 1000.0,
        "wall_s": (wall_ms / 1000.0) if wall_ms is not None else gpu_ms / 1000.0,
        "step_ms": step_ms,
        "pairs_per_sec_b": pairs_s,
        "gflops": gflops,
        "energy_err_pct": err_pct,
        "frames": frames,
    }


def parse_sweep_log(path: str):
    """Parse either a multi-run .out log or a single-run sweep_*.log file."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    gpu_match = re.search(r"\|\s+\d+\s+(NVIDIA[^\n|]+?)\s+(?:On|Off)\s+\|", text)
    gpu_name = gpu_match.group(1).strip() if gpu_match else None

    header_re = re.compile(
        r"---\s+Running\s+(nbody-[\w-]+)\s+with\s+(BLOCK|TILE)=(\d+)\s+---"
    )
    matches = list(header_re.finditer(text))
    records = []

    if matches:
        for idx, m in enumerate(matches):
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            rec = _extract_block_record(
                text[start:end],
                variant=m.group(1),
                param_type=m.group(2),
                param_val=int(m.group(3)),
            )
            if rec:
                records.append(rec)
    else:
        rec = _extract_block_record(text)
        if rec:
            records.append(rec)

    return gpu_name, records


def collect_inputs(paths: list):
    """Expand directories/globs and merge records (later files override matching (variant, size))."""
    expanded = []
    for p in paths:
        if os.path.isdir(p):
            expanded.extend(sorted(glob.glob(os.path.join(p, "sweep_*.log"))))
        else:
            matches = sorted(glob.glob(p))
            expanded.extend(matches if matches else [p])

    merged = {}
    gpu_name = None

    for fpath in expanded:
        if not os.path.isfile(fpath):
            print(f"[WARN] Skipping missing file: {fpath}", file=sys.stderr)
            continue
        g, recs = parse_sweep_log(fpath)
        if g:
            gpu_name = g
        for r in recs:
            merged[(r["variant"], r["size"])] = r

    order_map = {v: i for i, v in enumerate(VARIANT_ORDER)}
    records = sorted(
        merged.values(),
        key=lambda r: (order_map.get(r["variant"], 99), r["size"]),
    )
    return gpu_name or "Unknown GPU", records


def print_summary_table(gpu_name: str, records: list):
    """Print an ASCII comparison table with speedups relative to v1 and best v2."""
    v1_times = [r["gpu_s"] for r in records if r["variant"] == "nbody-cuda-v1"]
    v2_times = [r["gpu_s"] for r in records if r["variant"] == "nbody-cuda-v2"]
    v1_ref = min(v1_times) if v1_times else None
    v2_ref = min(v2_times) if v2_times else None

    print(f"\nGPU: {gpu_name}")
    if records and records[0]["N"] is not None:
        print(f"Dataset N={records[0]['N']:,} | Timesteps={records[0]['steps']}")
    print("-" * 92)
    print(
        f"{'Variant':<16} {'Block/Tile':>10} {'GPU Time(s)':>12} "
        f"{'Step(ms)':>10} {'GFLOP/s':>10} {'vs best v1':>11} {'vs best v2':>11} {'dE/E0':>8}"
    )
    print("-" * 92)

    for r in records:
        sp_v1 = f"{v1_ref / r['gpu_s']:.2f}x" if v1_ref else "n/a"
        sp_v2 = f"{v2_ref / r['gpu_s']:.2f}x" if v2_ref else "n/a"
        err_s = f"{r['energy_err_pct']:.4f}%" if r["energy_err_pct"] is not None else "n/a"
        print(
            f"{r['variant']:<16} {r['size']:>10} {r['gpu_s']:>12.2f} "
            f"{r['step_ms']:>10.3f} {r['gflops']:>10.2f} {sp_v1:>11} {sp_v2:>11} {err_s:>8}"
        )
    print("-" * 92)


def plot_with_matplotlib(gpu_name: str, records: list, out_path: str):
    """Render a 3-panel matplotlib comparison figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    present = {r["variant"] for r in records}
    variants = [v for v in VARIANT_ORDER if v in present]
    for v in sorted(present):
        if v not in variants:
            variants.append(v)

    sizes = sorted({r["size"] for r in records})
    by_var_size = {(r["variant"], r["size"]): r for r in records}

    v1_times = [r["gpu_s"] for r in records if r["variant"] == "nbody-cuda-v1"]
    v2_times = [r["gpu_s"] for r in records if r["variant"] == "nbody-cuda-v2"]
    if v1_times:
        ref_time, ref_label = min(v1_times), "Best v1"
    elif v2_times:
        ref_time, ref_label = min(v2_times), "Best v2"
    else:
        ref_time, ref_label = max(r["gpu_s"] for r in records), "Slowest Run"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    x = np.arange(len(sizes))
    n_vars = len(variants)
    width = min(0.25, 0.72 / max(n_vars, 1))

    # Panel 1: Total GPU time (lower is better)
    ax = axes[0]
    for idx, var in enumerate(variants):
        vals = [by_var_size.get((var, s), {}).get("gpu_s", 0.0) for s in sizes]
        offset = (idx - (n_vars - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=VARIANT_LABELS.get(var, var),
            color=VARIANT_COLORS.get(var, "#666666"),
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.1f}s",
                        ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Block / Tile Size")
    ax.set_ylabel("Total GPU Time (s) — lower is better")
    ax.set_title("Total GPU Runtime")
    ax.set_ylim(0, max(r["gpu_s"] for r in records) * 1.28)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Throughput (GFLOP/s, higher is better)
    ax = axes[1]
    for var in variants:
        xs = [s for s in sizes if (var, s) in by_var_size]
        vals = [by_var_size[(var, s)]["gflops"] for s in xs]
        ax.plot(xs, vals, marker="o", lw=2,
                label=VARIANT_LABELS.get(var, var),
                color=VARIANT_COLORS.get(var, "#666666"))
        y_off = -12 if (var == "nbody-opt" and "nbody-cuda-v2" in present) else 6
        for s, v in zip(xs, vals):
            ax.annotate(f"{v:.0f}", (s, v), textcoords="offset points", xytext=(0, y_off),
                        ha="center", fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Block / Tile Size")
    ax.set_ylabel("Effective Performance (GFLOP/s)")
    ax.set_title("Compute Throughput")
    ax.set_ylim(0, max(r["gflops"] for r in records) * 1.18)
    ax.grid(True, alpha=0.25)

    # Panel 3: Speedup vs reference
    ax = axes[2]
    max_sp = 1.0
    for idx, var in enumerate(variants):
        vals = [
            (ref_time / by_var_size[(var, s)]["gpu_s"]) if (var, s) in by_var_size else 0.0
            for s in sizes
        ]
        max_sp = max(max_sp, max(vals, default=1.0))
        offset = (idx - (n_vars - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=VARIANT_LABELS.get(var, var),
            color=VARIANT_COLORS.get(var, "#666666"),
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}x",
                        ha="center", va="bottom", fontsize=7, rotation=90)
    ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Block / Tile Size")
    ax.set_ylabel(f"Speedup vs. {ref_label}")
    ax.set_title(f"Speedup Relative to {ref_label}")
    ax.set_ylim(0, max_sp * 1.25)
    ax.grid(axis="y", alpha=0.25)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.93),
               ncol=len(variants), frameon=True, fontsize=9)

    n_part = records[0]["N"]
    steps = records[0]["steps"]
    fig.suptitle(f"N-Body CUDA Sweep ({gpu_name} | N={n_part:,} | {steps} steps)",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved matplotlib chart -> {out_path}")


def write_svg_fallback(gpu_name: str, records: list, out_path: str):
    """Write a standalone 2-panel SVG chart using only Python stdlib."""
    present = {r["variant"] for r in records}
    variants = [v for v in VARIANT_ORDER if v in present]
    sizes = sorted({r["size"] for r in records})
    by_var_size = {(r["variant"], r["size"]): r for r in records}

    W, H = 1040, 440
    max_time = max(r["gpu_s"] for r in records) * 1.15
    max_gflops = max(r["gflops"] for r in records) * 1.15

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{W//2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#222">'
        f'N-Body CUDA Sweep ({gpu_name} | N={records[0]["N"]:,} | {records[0]["steps"]} steps)</text>',
    ]

    lx = 320
    for var in variants:
        lines.append(f'<rect x="{lx}" y="44" width="14" height="14" fill="{VARIANT_COLORS.get(var, "#666")}"/>')
        lines.append(f'<text x="{lx+20}" y="56" font-family="sans-serif" font-size="12" fill="#333">{VARIANT_LABELS.get(var, var)}</text>')
        lx += 140

    def draw_bar_panel(x0, y0, pw, ph, title, ylabel, val_fn, y_max, fmt):
        lines.append(f'<text x="{x0 + pw//2}" y="{y0 - 10}" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#222">{title}</text>')
        lines.append(f'<text x="{x0 - 44}" y="{y0 + ph//2}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#444" transform="rotate(-90 {x0-44} {y0+ph//2})">{ylabel}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/>')

        for i in range(5):
            frac = i / 4.0
            yy = y0 + ph - frac * ph
            yv = frac * y_max
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e5e5e5"/>')
            lines.append(f'<text x="{x0-6}" y="{yy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#555">{yv:.0f}</text>')

        group_w = pw / len(sizes)
        n_vars = len(variants)
        bar_w = group_w / (n_vars + 1.2)
        for gi, s in enumerate(sizes):
            cx = x0 + (gi + 0.5) * group_w
            lines.append(f'<text x="{cx:.1f}" y="{y0+ph+18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333">{s}</text>')
            for vi, var in enumerate(variants):
                r = by_var_size.get((var, s))
                if not r:
                    continue
                val = val_fn(r)
                bh = (val / y_max) * ph
                bx = cx + (vi - n_vars / 2.0) * bar_w + 1
                by = y0 + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" fill="{VARIANT_COLORS.get(var, "#666")}"/>')
                lines.append(f'<text x="{bx + (bar_w-2)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-family="sans-serif" font-size="9" fill="#222">{fmt.format(val)}</text>')
        lines.append(f'<text x="{x0 + pw//2}" y="{y0+ph+38}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#444">Block / Tile Size</text>')

    draw_bar_panel(75, 90, 410, 290, "Total GPU Time (lower is better)", "GPU Time (s)", lambda r: r["gpu_s"], max_time, "{:.1f}")
    draw_bar_panel(575, 90, 410, 290, "Effective Throughput (higher is better)", "GFLOP/s", lambda r: r["gflops"], max_gflops, "{:.0f}")
    lines.append("</svg>")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved SVG chart (matplotlib not installed) -> {out_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Visualize N-body CUDA sweep output (.out or sweep_*.log files)"
    )
    ap.add_argument(
        "inputs",
        nargs="*",
        help="One or more .out logs, sweep_*.log files, or a results directory (default: results/sweep_*.log)",
    )
    ap.add_argument("--out", default="results/sweep_comparison.png", help="Output chart path (.png or .svg)")
    ap.add_argument("--gpu", default=None, help="Optional GPU name override for chart title")
    args = ap.parse_args()

    inputs = args.inputs
    if not inputs:
        sweep_logs = sorted(glob.glob("results/sweep_*.log"))
        inputs = sweep_logs if sweep_logs else ["results/nbody-26560.out"]

    gpu_name, records = collect_inputs(inputs)
    if args.gpu:
        gpu_name = args.gpu

    if not records:
        print(f"[ERROR] No benchmark records found in {inputs}", file=sys.stderr)
        sys.exit(1)

    print_summary_table(gpu_name, records)

    try:
        import matplotlib  # noqa: F401
        plot_with_matplotlib(gpu_name, records, args.out)
    except ImportError:
        svg_path = os.path.splitext(args.out)[0] + ".svg"
        write_svg_fallback(gpu_name, records, svg_path)


if __name__ == "__main__":
    main()
