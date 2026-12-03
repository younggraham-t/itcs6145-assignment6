#!/usr/bin/env python3
"""
plot_energy.py — Compute exact KE(t), PE(t), E(t), and |dE/E0| on CPU from .nbod files
                 and generate an energy time-series plot + CSV for the report.

Uses an auto-compiled C + OpenMP/SIMD shared library via ctypes (if gcc is present)
for fast exact O(N^2) potential energy evaluation on CPU, with a NumPy fallback.

Examples:
    # Evaluate v1, v2, opt every 5th saved frame (steps 0, 50, 100, ..., 600)
    vis_tools/bin/python vis_tools/plot_energy.py results/v1-sim.nbod results/v2-sim.nbod results/opt-sim.nbod

    # Evaluate every single saved frame (all 61 frames)
    vis_tools/bin/python vis_tools/plot_energy.py results/v2-sim.nbod --stride 1
"""

import argparse
import csv
import ctypes
import os
import shutil
import struct
import subprocess
import sys
import time
import numpy as np


_C_SOURCE = r"""
#include <math.h>
#include <omp.h>

double compute_pe_exact(const float* x, const float* y, const float* z, const float* m,
                        int N, float G, float eps2) {
    double total_pe = 0.0;
    #pragma omp parallel for schedule(dynamic, 128) reduction(+:total_pe)
    for (int i = 0; i < N; ++i) {
        float xi = x[i], yi = y[i], zi = z[i];
        float sum = 0.0f;
        #pragma omp simd reduction(+:sum)
        for (int j = i + 1; j < N; ++j) {
            float dx = x[j] - xi;
            float dy = y[j] - yi;
            float dz = z[j] - zi;
            float d2 = dx * dx + dy * dy + dz * dz + eps2;
            sum += m[j] / sqrtf(d2);
        }
        total_pe += -(double)G * (double)m[i] * (double)sum;
    }
    return total_pe;
}
"""


def get_pe_kernel():
    """Compile (once) and load the OpenMP+SIMD potential energy C kernel if gcc is available."""
    gcc = shutil.which("gcc")
    if not gcc:
        return None

    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__")
    os.makedirs(cache_dir, exist_ok=True)
    c_path = os.path.join(cache_dir, "_pe_cpu.c")
    so_path = os.path.join(cache_dir, "_pe_cpu.so")

    need_build = not os.path.exists(so_path)
    if not need_build:
        with open(c_path, "r", encoding="utf-8") as f:
            if f.read() != _C_SOURCE:
                need_build = True

    if need_build:
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(_C_SOURCE)
        cmd = [gcc, "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[WARN] gcc build failed, falling back to NumPy: {res.stderr}", file=sys.stderr)
            return None

    lib = ctypes.CDLL(so_path)
    lib.compute_pe_exact.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
    ]
    lib.compute_pe_exact.restype = ctypes.c_double
    return lib.compute_pe_exact


def compute_pe_numpy(x, y, z, m, G, eps2, block=512):
    """Chunked pure-NumPy fallback for exact potential energy."""
    N = len(x)
    total_pe = 0.0
    for i0 in range(0, N, block):
        i1 = min(i0 + block, N)
        dx = x[None, i0 + 1:] - x[i0:i1, None]
        dy = y[None, i0 + 1:] - y[i0:i1, None]
        dz = z[None, i0 + 1:] - z[i0:i1, None]
        # Mask out j <= i
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(i0 + 1, N)[None, :]
        d2 = dx * dx + dy * dy + dz * dz + eps2
        inv_r = np.where(cols > rows, 1.0 / np.sqrt(d2), 0.0)
        total_pe += -float(G) * float(np.sum((m[i0:i1, None] * m[None, i0 + 1:]) * inv_r))
    return total_pe


def read_ic_masses(ic_path: str):
    """Read G, eps, and particle masses m[N] from the IC .dat file."""
    with open(ic_path, "rb") as f:
        magic, version, N = struct.unpack("<QII", f.read(16))
        G, eps, dt = struct.unpack("<ddd", f.read(24))
        f.read(32)
        f.read(16)  # step, t0
        f.seek(6 * N * 4, os.SEEK_CUR)  # skip x, y, z, vx, vy, vz
        m = np.frombuffer(f.read(N * 4), dtype=np.float32).copy()
    return int(N), float(G), float(eps), m


def iter_nbod_frames(nbod_path: str, stride: int = 1):
    """Yield (frame_idx, step, t, x, y, z, vx, vy, vz) from a .nbod trajectory."""
    with open(nbod_path, "rb") as f:
        magic, version, N = struct.unpack("<QII", f.read(16))
        G, eps, dt = struct.unpack("<ddd", f.read(24))
        f.read(32)
        frame_bytes = 6 * N * 4
        # Determine total frames first so we always include the final frame
        f.seek(0, os.SEEK_END)
        total_frames = (f.tell() - 72) // (16 + frame_bytes)
        f.seek(72)

        idx = 0
        while idx < total_frames:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            step, sim_t = struct.unpack("<Qd", hdr)
            if (idx % stride == 0) or (idx == total_frames - 1):
                data = f.read(frame_bytes)
                if len(data) < frame_bytes:
                    break
                arr = np.frombuffer(data, dtype=np.float32).copy()
                x, y, z, vx, vy, vz = [np.ascontiguousarray(arr[k * N:(k + 1) * N]) for k in range(6)]
                yield idx, int(step), float(sim_t), x, y, z, vx, vy, vz
            else:
                f.seek(frame_bytes, os.SEEK_CUR)
            idx += 1


def evaluate_trajectory(nbod_path: str, m: np.ndarray, G: float, eps: float, stride: int, pe_fn):
    """Compute KE, PE, E, and |dE/E0| across frames of one .nbod file."""
    N = len(m)
    eps2 = float(eps * eps)
    m64 = m.astype(np.float64)
    rows = []
    e0 = None
    t_start = time.time()

    print(f"\n[eval] {nbod_path} (stride={stride})")
    for idx, step, sim_t, x, y, z, vx, vy, vz in iter_nbod_frames(nbod_path, stride=stride):
        t0 = time.time()
        v2 = vx.astype(np.float64) ** 2 + vy.astype(np.float64) ** 2 + vz.astype(np.float64) ** 2
        ke = 0.5 * float(np.sum(m64 * v2))

        if pe_fn is not None:
            pe = pe_fn(x.ctypes.data, y.ctypes.data, z.ctypes.data, m.ctypes.data, N, float(G), float(eps2))
        else:
            pe = compute_pe_numpy(x, y, z, m, G, eps2)

        tot = ke + pe
        if e0 is None:
            e0 = tot
        rel_err_pct = abs((tot - e0) / e0) * 100.0
        rows.append({
            "file": os.path.basename(nbod_path),
            "step": step,
            "t": sim_t,
            "ke": ke,
            "pe": pe,
            "total_e": tot,
            "rel_err_pct": rel_err_pct,
        })
        print(f"  step={step:>4}  t={sim_t:>6.3f}  KE={ke: .6e}  PE={pe: .6e}  "
              f"E={tot: .6e}  |dE/E0|={rel_err_pct:.4f}%  ({time.time() - t0:.2f}s)")

    print(f"  Done {len(rows)} frames in {time.time() - t_start:.1f}s")
    return rows


def plot_energy_curves(series_dict: dict, out_path: str):
    """Render 2-panel energy conservation figure: (1) KE, PE, E(t), (2) |dE/E0| %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "v1-sim": "#e05a47",
        "v2-sim": "#2b7bba",
        "opt-sim": "#2ca02c",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    # Panel 1: Energy components (KE, PE, Total E) from the primary trajectory
    first_label, first_rows = next(iter(series_dict.items()))
    ts = [r["t"] for r in first_rows]
    kes = [r["ke"] for r in first_rows]
    pes = [r["pe"] for r in first_rows]
    tots = [r["total_e"] for r in first_rows]

    ax1.plot(ts, kes, marker="o", ms=3.5, lw=1.8, color="#e67e22", label="Kinetic Energy (KE)")
    ax1.plot(ts, pes, marker="s", ms=3.5, lw=1.8, color="#3498db", label="Potential Energy (PE)")
    ax1.plot(ts, tots, marker="^", ms=3.5, lw=2.0, color="#111111", label=f"Total Energy E ({first_label})")
    ax1.axhline(0.0, color="gray", lw=0.7, ls=":", alpha=0.6)
    ax1.set_xlabel("Simulation Time (t)")
    ax1.set_ylabel("Energy (natural units)")
    ax1.set_title("Energy Components Over Time")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    # Panel 2: Relative total energy drift |dE / E0| (%) across variants
    max_err = 0.0
    for label, rows in series_dict.items():
        t_v = [r["t"] for r in rows]
        err_v = [r["rel_err_pct"] for r in rows]
        max_err = max(max_err, max(err_v, default=0.0))
        c = colors.get(label, None)
        ax2.plot(t_v, err_v, marker="o", ms=4, lw=1.8, label=label, color=c)

    ax2.axhline(1.0, color="#c0392b", ls="--", lw=1.5, label="1.0% Requirement Limit")
    ax2.set_xlabel("Simulation Time (t)")
    ax2.set_ylabel("Relative Energy Error |ΔE / E₀| (%)")
    ax2.set_title("Total Energy Conservation Check")
    ax2.set_ylim(0, max(1.15, max_err * 1.25))
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("N-Body Energy Conservation (galaxy-256k, Leapfrog Integration)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved energy plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Compute exact energy time-series on CPU from .nbod files")
    ap.add_argument("nbod_files", nargs="*", help=".nbod files (default: existing results/*-sim.nbod)")
    ap.add_argument("--ic", default="IC_gen/galaxy-256k.dat", help="IC .dat file for particle masses")
    ap.add_argument("--stride", type=int, default=5, help="Evaluate every Nth saved frame (default: 5 -> every 50 steps)")
    ap.add_argument("--csv", default="results/energy_timeseries.csv", help="Output CSV path")
    ap.add_argument("--out", default="results/energy_timeseries.png", help="Output PNG path")
    ap.add_argument("--from-csv", action="store_true", help="Re-plot directly from existing --csv without recomputing")
    args = ap.parse_args()

    series_dict = {}

    if args.from_csv:
        with open(args.csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                label = os.path.splitext(row["file"])[0]
                series_dict.setdefault(label, []).append({
                    "file": row["file"],
                    "step": int(row["step"]),
                    "t": float(row["t"]),
                    "ke": float(row["ke"]),
                    "pe": float(row["pe"]),
                    "total_e": float(row["total_e"]),
                    "rel_err_pct": float(row["rel_err_pct"]),
                })
    else:
        nbod_files = args.nbod_files
        if not nbod_files:
            candidates = ["results/v1-sim.nbod", "results/v2-sim.nbod", "results/opt-sim.nbod"]
            nbod_files = [p for p in candidates if os.path.isfile(p)]
        if not nbod_files:
            print("[ERROR] No .nbod files found.", file=sys.stderr)
            sys.exit(1)

        N, G, eps, m = read_ic_masses(args.ic)
        pe_fn = get_pe_kernel()
        all_rows = []

        for path in nbod_files:
            label = os.path.splitext(os.path.basename(path))[0]
            rows = evaluate_trajectory(path, m, G, eps, args.stride, pe_fn)
            series_dict[label] = rows
            all_rows.extend(rows)

        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "step", "t", "ke", "pe", "total_e", "rel_err_pct"])
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved CSV -> {args.csv}")

    plot_energy_curves(series_dict, args.out)


if __name__ == "__main__":
    main()
