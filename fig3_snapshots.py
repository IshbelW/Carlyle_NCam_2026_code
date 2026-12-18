"""
fig3_snapshots.py -- Figure 3: image snapshots from the NCAM video, discrete night on the top row, diffuse night on the bottom row.

Make the snapshot pictures with video.py (--snap ...).  For a paper figure, add --snap-clean to that command so the pictures carry no
big clock/labels; this script then adds small UT labels, panel letters, a compass direction on each side of every picture, and
(optionally) a dashed line marking the keogram slice.
(If you give it snapshots that already have the big clock burned in, it simply tiles them.)

Example
  python fig3_snapshots.py \\
     --discrete ~/ncam/figs/discrete_clean_snap_075845.png ~/ncam/figs/discrete_clean_snap_075950.png ~/ncam/figs/discrete_clean_snap_080130.png \\
     --diffuse  ~/ncam/figs/diffuse_clean_snap_104600.png  ~/ncam/figs/diffuse_clean_snap_105100.png  ~/ncam/figs/diffuse_clean_snap_105300.png \\
     --slice-off-discrete 25 --slice-off-diffuse 60 --out ~/ncam/figs/fig3

Compass:  one label at the middle of each edge of the picture, giving the direction on the ground that lies that way (top, right, bottom, left).
  --compass-discrete S E N W        (camera looking north and tilted up: the top of the image is towards the zenith, i.e. towards the south,
                                     the bottom towards the northern horizon; right = east, left = west)   <- the default
  --compass-diffuse  SE NE NW SW    (camera looking at the zenith with the top of the image towards the south-east; seen as in a true view of
                                     the sky, so right = north-east and left = south-west)                  <- the default
  --compass-first-only  label only the first picture of each row;   --no-compass  no labels
Slice lines:  --slice-off-discrete 25 --slice-off-diffuse 60   (bins from the image centre, as --off-x in ladder.py; --slice-nbins 260 = bins across the image)

UT labels are read from the file names (..._snap_HHMMSS.png).  Override with --discrete-times 07:58:45 ... / --diffuse-times ...
Options: --snap-dt 5 (shown in the label), --dates "15 Mar 2021" "13 Mar 2021", --label-left "Discrete" "Diffuse",
         --fig-width 10, --dpi 300, --pdf, --hspace 0.03 --wspace 0.03
"""
import argparse, re, os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ut_from_name(path):
    m = re.search(r"_snap_(\d{2})(\d{2})(\d{2})", os.path.basename(path))
    return f"{m.group(1)}:{m.group(2)}:{m.group(3)}" if m else ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discrete", nargs="+", required=True); p.add_argument("--diffuse", nargs="+", required=True)
    p.add_argument("--discrete-times", nargs="*", default=None); p.add_argument("--diffuse-times", nargs="*", default=None)
    p.add_argument("--dates", nargs=2, default=["15 Mar 2021", "13 Mar 2021"])
    p.add_argument("--label-left", nargs=2, default=["Discrete", "Diffuse"])
    p.add_argument("--snap-dt", type=float, default=5.0)
    p.add_argument("--compass-discrete", nargs=4, default=["S", "E", "N", "W"], metavar=("TOP", "RIGHT", "BOTTOM", "LEFT"))
    p.add_argument("--compass-diffuse", nargs=4, default=["SE", "NE", "NW", "SW"], metavar=("TOP", "RIGHT", "BOTTOM", "LEFT"))
    p.add_argument("--compass-first-only", action="store_true"); p.add_argument("--no-compass", action="store_true")
    p.add_argument("--slice-off-discrete", type=float, default=None); p.add_argument("--slice-off-diffuse", type=float, default=None); p.add_argument("--slice-nbins", type=float, default=260.0)
    p.add_argument("--fig-width", type=float, default=10.0); p.add_argument("--dpi", type=int, default=250); p.add_argument("--pdf", action="store_true")
    p.add_argument("--hspace", type=float, default=0.03); p.add_argument("--wspace", type=float, default=0.03)
    p.add_argument("--out", required=True)
    A = p.parse_args()

    rows = [(A.discrete, A.discrete_times or [ut_from_name(f) for f in A.discrete], A.dates[0], A.label_left[0], A.slice_off_discrete, A.compass_discrete),
            (A.diffuse, A.diffuse_times or [ut_from_name(f) for f in A.diffuse], A.dates[1], A.label_left[1], A.slice_off_diffuse, A.compass_diffuse)]
    ncol = max(len(r[0]) for r in rows)
    im0 = Image.open(rows[0][0][0]); aspect = im0.height / im0.width
    fig, axs = plt.subplots(2, ncol, figsize=(A.fig_width, A.fig_width / ncol * aspect * 2), squeeze=False,
                            gridspec_kw=dict(hspace=A.hspace, wspace=A.wspace))
    letters = iter("abcdefghijkl")
    box = dict(facecolor="black", edgecolor="none", alpha=0.55, pad=2)
    for r, (files, times, date, lab, soff, comp) in enumerate(rows):
        for c in range(ncol):
            a = axs[r, c]; a.set_xticks([]); a.set_yticks([])
            if c >= len(files):
                a.axis("off"); continue
            im = Image.open(files[c]).convert("RGB"); a.imshow(np.asarray(im), interpolation="nearest")
            W = im.width; H = im.height
            if soff is not None:                                                 # dashed line along the slice used for the keograms
                xp = (0.5 + soff / A.slice_nbins) * W
                a.plot([xp, xp], [0, H - 1], color="white", lw=0.9, ls=(0, (4, 4)), alpha=0.9)
                a.set_xlim(-0.5, W - 0.5); a.set_ylim(H - 0.5, -0.5)
            a.text(0.015, 0.985, f"({next(letters)})", transform=a.transAxes, va="top", ha="left", fontsize=11, fontweight="bold", color="white", bbox=box)
            a.text(0.985, 0.985, f"{times[c]} UT", transform=a.transAxes, va="top", ha="right", fontsize=10, fontweight="bold", color="white", bbox=box)
            if c == 0:
                a.text(0.015, 0.03, f"{lab}, {date}\n{A.snap_dt:g} s integration", transform=a.transAxes, va="bottom", ha="left", fontsize=7.5, color="white", bbox=box)
            if not A.no_compass and (c == 0 or not A.compass_first_only):
                top, right, bottom, left = comp
                kw = dict(transform=a.transAxes, fontsize=9, fontweight="bold", color="white", bbox=box)
                a.text(0.5, 0.975, top, va="top", ha="center", **kw)
                a.text(0.5, 0.025, bottom, va="bottom", ha="center", **kw)
                a.text(0.012, 0.5, left, va="center", ha="left", **kw)
                a.text(0.988, 0.5, right, va="center", ha="right", **kw)

    fig.savefig(A.out + ".png", dpi=A.dpi, bbox_inches="tight", pad_inches=0.02)
    if A.pdf: fig.savefig(A.out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote", A.out + ".png")


if __name__ == "__main__":
    main()