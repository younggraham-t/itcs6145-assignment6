#!/usr/bin/env python3
"""
render_trajectory.py  —  Trajectory Renderer
============================================================
Renders a .nbod trajectory file to MP4 with a per-frame watermark.

Script usage
------------
  python3 render_trajectory.py --traj sim.nbod --user-id jwang96
  python3 render_trajectory.py --traj sim.nbod --user-id jwang96 \
      --out jwang96_256k.mp4 --fps 30 --dpi 150 --subsample 30000

Import usage (notebook)
-----------------------
  from render_trajectory import read_nbod, render_trajectory
  traj = read_nbod("sim.nbod")
  render_trajectory(traj, user_id="jwang96", out_path="jwang96_256k.mp4")

Requirements
------------
  pip install imageio imageio-ffmpeg matplotlib numpy

Layout (each frame)
-------------------
  +----------------------------+------------------+
  |                            |   x-z projection |
  |   main x-y scatter         |   (inset)        |
  |   plasma colormap          +------------------+
  |                            | energy proxy plot|
  +----------------------------+------------------+
  | jwang96 - simulation animation  (watermark, every frame)
"""

import argparse, os, struct, sys, time
import imageio, imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
import numpy as np

BG  = '#050810'
TXT = '#c8d0e8'
MUT = '#5a6480'


# ════════════════════════════════════════════════════════════════
# Reader
# ════════════════════════════════════════════════════════════════

def read_nbod(path):
    """
    Read all frames from a .nbod trajectory file.
    Returns a dict with N, G, eps, dt, n_frames, frames, sp_min,
    sp_max, and bounds.
    """
    MAGIC = 0x4E424F4453494D00
    with open(path, 'rb') as f:
        magic, version, N = struct.unpack('<QII', f.read(16))
        G, eps, dt        = struct.unpack('<ddd', f.read(24))
        f.read(32)
        frames = []
        while True:
            hdr = f.read(16)
            if len(hdr) < 16: break
            step, t = struct.unpack('<Qd', hdr)
            data    = f.read(6 * N * 4)
            if len(data) < 6 * N * 4: break
            arr = np.frombuffer(data, dtype=np.float32).copy()
            x, y, z, vx, vy, vz = [arr[i*N:(i+1)*N] for i in range(6)]
            frames.append(dict(
                step=int(step), t=float(t),
                x=x, y=y, z=z, vx=vx, vy=vy, vz=vz,
                speed=np.sqrt(vx**2 + vy**2 + vz**2)))

    if not frames:
        raise ValueError(f"No frames in {path}")
    if magic != MAGIC:
        print(f"[WARN] unexpected magic 0x{magic:016X}")

    sp_min = float(min(f['speed'].min() for f in frames))
    sp_max = float(max(f['speed'].max() for f in frames))
    pad    = lambda a: (float(a.min()), float(a.max()))
    bounds = dict(
        x=pad(np.concatenate([f['x'] for f in frames])),
        y=pad(np.concatenate([f['y'] for f in frames])),
        z=pad(np.concatenate([f['z'] for f in frames])))

    print(f"[read]  {path}")
    print(f"        N={N:,}  frames={len(frames)}"
          f"  t=[{frames[0]['t']:.3f}, {frames[-1]['t']:.3f}]  dt={dt}")
    return dict(N=int(N), G=float(G), eps=float(eps), dt=float(dt),
                n_frames=len(frames), frames=frames,
                sp_min=sp_min, sp_max=sp_max, bounds=bounds)


# ════════════════════════════════════════════════════════════════
# Renderer
# ════════════════════════════════════════════════════════════════

def render_trajectory(
        traj,
        user_id,
        out_path   = 'trajectory.mp4',
        fps        = 24,
        dpi        = 120,
        width_in   = 10.0,
        height_in  = 8.0,
        subsample  = None,
        proj_main  = ('x', 'y'),
        proj_inset = ('x', 'z'),
        cmap       = 'plasma'):
    """
    Render trajectory to MP4 with a watermark on every frame.

    Parameters
    ----------
    traj        : dict from read_nbod()
    user_id     : string used in watermark, e.g. "jwang96"
    out_path    : output .mp4 filename
    fps         : frames per second
    dpi         : render resolution (120 = good; 150 for reports)
    width_in    : figure width inches  (width_in * dpi must be div by 16)
    height_in   : figure height inches (height_in * dpi must be div by 16)
    subsample   : max particles per frame  (None = all; ~20k-40k for 256k N)
    proj_main   : (x_col, y_col) for the large panel
    proj_inset  : (x_col, y_col) for the small inset panel
    cmap        : matplotlib colormap name for particle speed
    """
    frames = traj['frames']
    N      = traj['N']
    NF     = len(frames)
    norm   = Normalize(vmin=traj['sp_min'], vmax=traj['sp_max'])
    bnd    = traj['bounds']
    xa, ya = proj_main
    xi, yi = proj_inset

    # particle subset (same random indices every frame)
    n_show = N if subsample is None else min(int(subsample), N)
    idx    = np.random.default_rng(42).choice(N, n_show, replace=False)
    alpha  = float(np.clip(6000 / n_show, 0.04, 0.65))
    s_main = float(np.clip(4000 / n_show, 0.2,  4.0))
    s_ins  = float(np.clip(2500 / n_show, 0.1,  2.5))

    def _pad(lo, hi, f=0.04):
        d = (hi - lo) * f; return lo - d, hi + d

    # round pixel dims to nearest multiple of 16
    pw = round(width_in  * dpi / 16) * 16
    ph = round(height_in * dpi / 16) * 16
    width_in  = pw / dpi
    height_in = ph / dpi

    # ── figure ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(width_in, height_in), facecolor=BG, dpi=dpi)
    gs  = GridSpec(2, 2, figure=fig,
                   width_ratios=[3, 1], height_ratios=[3, 1],
                   hspace=0.08, wspace=0.10,
                   left=0.07, right=0.97, top=0.95, bottom=0.09)

    ax_main  = fig.add_subplot(gs[:, 0])   # large left
    ax_inset = fig.add_subplot(gs[0, 1])   # top-right: second projection
    ax_plot  = fig.add_subplot(gs[1, 1])   # bottom-right: KE proxy

    def _style(ax, ls=7):
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_edgecolor('#1e2540'); sp.set_linewidth(0.4)
        ax.tick_params(colors=MUT, labelsize=ls, length=2)

    _style(ax_main, 8); _style(ax_inset, 6); _style(ax_plot, 6)

    ax_main.set_xlim([-50, 50]); ax_main.set_ylim([-50, 50])
    ax_main.set_xlabel(xa, color=MUT, fontsize=9)
    ax_main.set_ylabel(ya, color=MUT, fontsize=9)

    ax_inset.set_xlim([-50, 50]); ax_inset.set_ylim([-50, 50])
    ax_inset.set_xlabel(xi, color=MUT, fontsize=7)
    ax_inset.set_ylabel(yi, color=MUT, fontsize=7)

    # energy proxy (pre-computed for all frames)
    ke_all = [float((f['speed'][idx]**2).mean() * 0.5) for f in frames]
    ke0    = ke_all[0] or 1.0
    ke_rel = [k / ke0 for k in ke_all]
    ax_plot.set_xlim([-50, 50])
    ax_plot.set_ylim([-50, 50])
    ax_plot.axhline(1.0, color='white', lw=0.5, alpha=0.2, ls='--')
    ax_plot.set_xlabel('time',        color=MUT, fontsize=7)
    ax_plot.set_ylabel('\u27e8KE\u27e9/\u27e8KE\u27e9\u2080',
                       color=MUT, fontsize=7)
    line_ke, = ax_plot.plot([], [], color='#4f8ef7', lw=1.2)

    # speed colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax_main, fraction=0.025, pad=0.01)
    cb.set_label('speed', color=TXT, fontsize=8, rotation=270, labelpad=10)
    cb.ax.yaxis.set_tick_params(color=MUT, labelsize=6)

    # simulation title (updated each frame)
    title = ax_main.set_title(
        '', color=TXT, fontsize=11, fontfamily='monospace', pad=5)

    # particle count (static)
    ax_main.text(0.01, 0.99,
        'N = {:,}'.format(N) +
        ('  (showing {:,})'.format(n_show) if n_show < N else ''),
        transform=ax_main.transAxes,
        color=MUT, fontsize=8, va='top', ha='left', fontfamily='monospace')

    # ── WATERMARK ─────────────────────────────────────────────────
    # Placed at figure-level (not axes-level) so it sits in the
    # bottom-left corner outside all panels.  The semi-transparent
    # black background pill makes it readable over any colour.
    fig.text(
        0.005, 0.003,
        '{} \u2014 simulation animation'.format(user_id),  # em-dash separator
        fontsize=12,
        color='white',
        alpha=0.92,
        fontfamily='monospace',
        fontweight='bold',
        va='bottom',
        ha='left',
        bbox=dict(boxstyle='round,pad=0.3',
                  facecolor='black', alpha=0.50, edgecolor='none'),
    )

    # initial scatter plots
    fr0 = frames[0]
    c0  = plt.get_cmap(cmap)(norm(fr0['speed'][idx]))
    scat_main  = ax_main.scatter(
        fr0[xa][idx], fr0[ya][idx],
        c=c0, s=s_main, alpha=alpha, linewidths=0)
    scat_inset = ax_inset.scatter(
        fr0[xi][idx], fr0[yi][idx],
        c=c0, s=s_ins,  alpha=alpha*0.8, linewidths=0)

    # ── writer ────────────────────────────────────────────────────
    print('\n[render]  {}'.format(out_path))
    print('  ffmpeg  : {}'.format(imageio_ffmpeg.get_ffmpeg_exe()))
    print('  frames  : {}  at {} fps  (~{:.1f}s video)'.format(
          NF, fps, NF/fps))
    print('  N       : {:,}  (showing {:,})'.format(N, n_show))
    print('  canvas  : {}x{} px'.format(pw, ph))

    writer = imageio.get_writer(
        out_path, fps=fps, quality=8,
        ffmpeg_params=['-pix_fmt',  'yuv420p',
                       '-movflags', '+faststart'],
        ffmpeg_log_level='quiet')

    t_buf, ke_buf = [], []
    t0 = time.time()

    for fi, fr in enumerate(frames):
        c = plt.get_cmap(cmap)(norm(fr['speed'][idx]))

        scat_main.set_offsets(np.column_stack([fr[xa][idx], fr[ya][idx]]))
        scat_main.set_facecolor(c)

        scat_inset.set_offsets(np.column_stack([fr[xi][idx], fr[yi][idx]]))
        scat_inset.set_facecolor(c)

        t_buf.append(fr['t'])
        ke_buf.append(ke_rel[fi])
        line_ke.set_data(t_buf, ke_buf)

        title.set_text('t = {:.4f}  |  step {:>6}'.format(fr['t'], fr['step']))

        fig.canvas.draw()
        # buffer_rgba() works on matplotlib >= 3.8 (replaces tostring_rgb)
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.append_data(buf)

        # progress bar
        elapsed = time.time() - t0
        eta     = elapsed / (fi + 1) * (NF - fi - 1)
        done    = (fi + 1) * 20 // NF
        bar     = '\u2588' * done + '\u2591' * (20 - done)
        print('\r  [{}] {:>3}/{:>3}  ETA {:>3.0f}s  '.format(
              bar, fi+1, NF, eta), end='', flush=True)

    writer.close()
    plt.close(fig)

    elapsed = time.time() - t0
    size_mb = os.path.getsize(out_path) / 1e6
    print('\n  Done {:.1f}s  ->  {}  ({:.1f} MB)\n'.format(
          elapsed, out_path, size_mb))
    return out_path


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════

def _cli():
    ap = argparse.ArgumentParser(
        description='Render a .nbod trajectory to MP4 with watermark.')
    ap.add_argument('--traj',       required=True,
                    help='.nbod file from nbody-cuda-v1')
    ap.add_argument('--user-id',    required=True,
                    help='Your user ID  e.g. jwang96')
    ap.add_argument('--out',        default=None,
                    help='Output .mp4  (default: <user-id>_pa4.mp4)')
    ap.add_argument('--fps',        type=int,   default=24)
    ap.add_argument('--dpi',        type=int,   default=120)
    ap.add_argument('--width',      type=float, default=10.0)
    ap.add_argument('--height',     type=float, default=8.0)
    ap.add_argument('--subsample',  type=int,   default=None,
                    help='Max particles per frame (default: all)')
    ap.add_argument('--proj-main',  nargs=2, default=['x','y'],
                    metavar=('X','Y'))
    ap.add_argument('--proj-inset', nargs=2, default=['x','z'],
                    metavar=('X','Y'))
    ap.add_argument('--cmap',       default='plasma')
    args = ap.parse_args()

    out  = args.out or '{}_pa4.mp4'.format(args.user_id)
    traj = read_nbod(args.traj)
    render_trajectory(
        traj,
        user_id    = args.user_id,
        out_path   = out,
        fps        = args.fps,
        dpi        = args.dpi,
        width_in   = args.width,
        height_in  = args.height,
        subsample  = args.subsample,
        proj_main  = tuple(args.proj_main),
        proj_inset = tuple(args.proj_inset),
        cmap       = args.cmap,
    )

if __name__ == '__main__':
    _cli()
