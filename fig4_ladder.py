"""
fig4_ladder.py -- Figure 4 (processed dt ladder) redrawn from the file ladder.py saved.  Takes seconds, reads no photons.

Run ladder.py once per night (with --smooth 5 --infill and the aperture options); it saves PREFIX_data.npz.  Then restyle freely here:

  python fig4_ladder.py ~/ncam/figs/discrete_y_s5_data.npz --out ~/ncam/figs/fig4_discrete
  python fig4_ladder.py ~/ncam/figs/diffuse_y_s5_data.npz  --out ~/ncam/figs/fig4_diffuse --dt-label ylabel --pdf

Options (all optional):
  --dts 10 1 0.05 0.025   show only these dt rows (must have been in the ladder run)
  --dt-label box|ylabel|both    where to write dt (default: white box in the panel)
  --box-info              also print the mean counts per block in the dt box
  --fig-width 7.5 --row-height 1.2 --dpi 300 --pdf --cmap viridis
  --no-gap-markers        hide the red triangles that mark interpolated gaps
  --axes y                show only one slice direction if the file holds both
"""
import argparse
from types import SimpleNamespace
import numpy as np
from ladder import load_npz, draw_ladder


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz"); p.add_argument("--out", required=True)
    p.add_argument("--dts", type=float, nargs="+", default=None)
    p.add_argument("--axes", choices=["x", "y", "both"], default="both")
    p.add_argument("--dt-label", choices=["box", "ylabel", "both"], default="box")
    p.add_argument("--box-info", action="store_true")
    p.add_argument("--no-gap-markers", action="store_true")
    p.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="override the y range (km) when the ladder was made with --elev")
    p.add_argument("--fig-width", type=float, default=None); p.add_argument("--row-height", type=float, default=1.25)
    p.add_argument("--dpi", type=int, default=200); p.add_argument("--pdf", action="store_true"); p.add_argument("--cmap", default="viridis")
    p.add_argument("--normalise", action="store_true"); p.add_argument("--norm-window", type=float, default=60.0); p.add_argument("--norm-range", default="30")
    A = p.parse_args()

    res, axes, dts, meta = load_npz(A.npz)
    if A.axes != "both":
        axes = [a for a in axes if a == A.axes]
    if A.dts:
        keep = [d for d in A.dts if any(abs(d - x) < 1e-9 for x in dts)]
        missing = [d for d in A.dts if d not in keep]
        if missing: print("not in the saved file (skipped):", missing)
        for ax in axes:                                   # keep the stats rows aligned with the chosen dts
            idx = [i for i, x in enumerate(dts) if any(abs(x - d) < 1e-9 for d in keep)]
            res[ax]["rows"] = [res[ax]["rows"][i] for i in idx]
        dts = [dts[i] for i in idx]
    S = SimpleNamespace(paper=True, ut_start=meta["ut_start"], date=meta["date"], R=meta["R"], smooth=meta["smooth"], has_ap=meta["has_ap"],
                        cmap=A.cmap, dt_label=A.dt_label, box_info=A.box_info, mark_gaps="none" if A.no_gap_markers else "top",
                        fig_width=A.fig_width, row_height=A.row_height, dpi=A.dpi, pdf=A.pdf,
                        normalise=A.normalise, norm_window=A.norm_window, norm_range=A.norm_range, scale="panel",
                        elev=meta.get("elev"), height=meta.get("height", 110.0), focal=meta.get("focal", 24.0), edge_mm=meta.get("edge_mm", 12.5),
                        ylim=(A.ylim if A.ylim else meta.get("ylim")), off_x=meta.get("off_x", 20), nbins=meta.get("nbins", 260))
    draw_ladder(res, axes, dts, S, meta["T0"], meta["T1"], A.out)
    print("wrote", A.out + "_ladder.png" + (" and .pdf" if A.pdf else ""))


if __name__ == "__main__":
    main()
