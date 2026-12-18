"""
fig2_context.py -- Figure 2: geomagnetic context (OMNI) beside the dt = 1 s keogram (aperture-corrected only if the ladder run used --aperture-csv), for both nights.

            LEFT                                          RIGHT
  top row   OMNI AU/AL (+ IMF Bz ...) around the 15 Mar    keogram, dt = 1 s, aperture-corrected   (DISCRETE)
            observation, NCAM interval highlighted
  bottom    same for 13 Mar                                 same                                    (DIFFUSE)
  (storm-phase order, not date order)

Inputs
  * two ladder.py data files (run ladder.py once per night with --dts including 1, WITHOUT --smooth, WITH the aperture options;
    it saves PREFIX_data.npz).  The NCAM time interval is read from them.
  * an OMNI file.  Either
      1-minute OMNI (recommended; the NCAM intervals are only 4-10 min long):
          curl -O https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/monthly_1min/omni_min202103.asc
      or your hourly omni2 .lst file (same fixed-width format as in Omnidata.ipynb).
    The format is detected automatically (--omni-format to force).

Example
  python fig2_context.py --discrete ~/ncam/figs/discrete_y_raw_data.npz --diffuse ~/ncam/figs/diffuse_y_raw_data.npz \\
        --omni ~/ncam/data/omni_min202103.asc --out ~/ncam/figs/fig2

Position along the slice in km (the same axis on both keograms)
  The slice is at fixed x, so rows are positions along sensor y.  Each row is converted to ground distance along the slice at the emission height with a
  pinhole camera model: a ray through focal-plane point (X, Y) mm (the ellipse semi-axes correspond to --edge-mm, focal length --focal) is intersected with a
  horizontal plane at --height km.  The camera optical axis is at elevation --elev-discrete / --elev-diffuse degrees (90 = zenith, no roll, image up = towards the zenith).
  For a tilted camera the km scale is NOT uniform (bins are longer on the ground towards the bottom of the image) and not symmetric about the image centre.
  Positions are relative to the image centre (centre of the optical axis), positive towards the top of the image.   Flat-earth approximation.
  Run ladder.py WITHOUT --R (this script does the km conversion).  Only for --axis y.
  --elev-discrete 60 --elev-diffuse 90    assumed camera elevations (defaults 90, 90)
  --height 110  --focal 24  --edge-mm 12.5   emission height (km), lens focal length (mm), focal-plane radius of the image ellipse (mm; 25 mm detector)
  --ylim -60 60                           the same y range (km) on both keograms (default: each trimmed to its own image)

Useful options
  --panels AEAL Bz V SYMH     which OMNI panels, top to bottom (default: AEAL Bz)
  --hours-before 3 --hours-after 3   width of the OMNI window around the NCAM interval (hours)
  --axis y|x                   which slice direction of the keogram to show (default y)
  --label-top "text"  --label-bottom "text"   row labels
  --hl-style band|edges|bracket   how the NCAM interval is marked (default: a light band);  --hl-alpha 0.35
  --no-trim                    keep the empty rows at the top/bottom of the keogram
  --pdf  --dpi 300  --fig-width 10  --row-height 3.2
Note: 1-minute OMNI solar-wind/IMF values are shifted to the bow-shock nose; add roughly 10-20 min of propagation to the ionosphere.
AU, AL, SYM/H are ground-based (not shifted).
"""
import argparse, datetime, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from ladder import load_npz, slice_km_edges

COLS_1MIN = ["year", "doy", "hour", "minute", "id_imf", "id_sw", "n_imf", "n_pl", "pct_interp", "timeshift", "rms_ts", "rms_pfn", "dbot",
             "B", "Bx", "By_gse", "Bz_gse", "By_gsm", "Bz_gsm", "rms_B", "rms_Bvec", "V", "Vx", "Vy", "Vz", "n", "T", "P", "E", "beta", "Ma",
             "Xs", "Ys", "Zs", "bsx", "bsy", "bsz", "AE", "AL", "AU", "SYMD", "SYMH", "ASYD", "ASYH", "PCN", "Mms"]
# hourly omni2 fixed-width columns, as used in Omnidata.ipynb
HOURLY_SPECS = [(0, 4), (4, 8), (8, 11), (11, 17), (17, 23), (23, 32), (32, 38), (38, 44), (44, 50), (50, 53), (53, 59), (59, 65), (65, 70), (70, 76)]
HOURLY_NAMES = ["year", "doy", "hour", "B", "Bz_gsm", "T", "n", "V", "Ma", "Kp", "Dst", "F107", "AE", "AL"]


def load_omni(path, fmt="auto"):
    with open(path) as fh:
        first = next(l for l in fh if l.strip())
    if fmt == "auto":
        fmt = "1min" if len(first.split()) >= 40 else "hourly"
    if fmt == "1min":
        d = pd.read_csv(path, sep=r"\s+", header=None, names=COLS_1MIN)
        d["time"] = pd.to_datetime(d.year.astype(str) + d.doy.astype(str).str.zfill(3) + d.hour.astype(str).str.zfill(2) + d.minute.astype(str).str.zfill(2), format="%Y%j%H%M")
    else:
        d = pd.read_fwf(path, colspecs=HOURLY_SPECS, header=None, names=HOURLY_NAMES)
        d = d.apply(pd.to_numeric, errors="coerce")                       # any stray text -> NaN rather than an error
        d["time"] = pd.to_datetime(d.year.astype(str) + d.doy.astype(str).str.zfill(3) + d.hour.astype(str).str.zfill(2), format="%Y%j%H")
    d = d.set_index("time")
    if "AU" not in d: d["AU"] = d["AE"] + d["AL"]                          # hourly file has AE, AL only; AE = AU - AL
    for c, bad in (("AE", 9999), ("AL", 9999), ("AU", 9999), ("SYMH", 9999), ("Bz_gsm", 999), ("V", 9999), ("Dst", 9999)):
        if c in d: d[c] = d[c].where(d[c].abs() < bad)                  # fill values -> NaN
    d.attrs["fmt"] = fmt
    return d


def segment_from_npz(meta):
    t0 = datetime.datetime.fromisoformat(meta["ut_date"]) + datetime.timedelta(
        seconds=sum(int(x) * m for x, m in zip(meta["ut_start"].split(":"), (3600, 60, 1))))
    return t0, t0 + datetime.timedelta(seconds=meta["T1"] - meta["T0"])


def draw_omni(cell, fig, om, t0, t1, args, letter):
    names = args.panels
    heights = [{"AEAL": 2.0, "Bz": 1.0, "V": 1.0, "SYMH": 1.0}[n] for n in names]
    sub = GridSpecFromSubplotSpec(len(names), 1, subplot_spec=cell, height_ratios=heights, hspace=0.08)
    w0 = t0 - datetime.timedelta(hours=args.hours_before); w1 = t1 + datetime.timedelta(hours=args.hours_after)
    s = om.loc[w0:w1]
    lo, hi = mdates.date2num(w0), mdates.date2num(w1)
    axs = []
    for i, n in enumerate(names):
        a = fig.add_subplot(sub[i], sharex=axs[0] if axs else None)
        x = mdates.date2num(s.index.to_pydatetime())
        step = "steps-post" if om.attrs["fmt"] == "hourly" else "default"
        if n == "AEAL":
            a.plot(x, s["AU"], color="0.45", lw=0.9, drawstyle=step, label="AU"); a.plot(x, s["AL"], color="tab:blue", lw=0.9, drawstyle=step, label="AL")
            a.axhline(0, color="k", lw=0.4); a.set_ylabel("AU, AL (nT)", fontsize=8); a.legend(fontsize=7, loc="lower left", frameon=False, ncol=2, handlelength=1.2)
        elif n == "Bz":
            a.plot(x, s["Bz_gsm"], color="tab:red", lw=0.8, drawstyle=step); a.axhline(0, color="k", lw=0.4); a.set_ylabel("$B_z$ (nT)", fontsize=8)
        elif n == "V":
            a.plot(x, s["V"], color="tab:green", lw=0.8, drawstyle=step); a.set_ylabel("$V_{sw}$ (km/s)", fontsize=8)
        elif n == "SYMH":
            a.plot(x, s["SYMH"] if "SYMH" in s else s["Dst"], color="tab:purple", lw=0.8, drawstyle=step); a.axhline(0, color="k", lw=0.4); a.set_ylabel("SYM-H (nT)", fontsize=8)
        x0, x1 = mdates.date2num(t0), mdates.date2num(t1)                                          # the NCAM interval
        narrow = (x1 - x0) < 0.006 * (hi - lo)                                                      # a sliver: make sure it stays visible
        if args.hl_style == "band":
            a.axvspan(x0, x1, color="orange", alpha=args.hl_alpha, lw=0)
            if narrow: a.axvline(0.5 * (x0 + x1), color="darkorange", lw=1.0)
        elif args.hl_style == "edges":
            a.axvline(x0, color="darkorange", lw=0.9); a.axvline(x1, color="darkorange", lw=0.9)
        a.tick_params(labelsize=7); a.set_xlim(lo, hi); a.grid(alpha=0.25, lw=0.4); a.yaxis.set_label_coords(-0.12, 0.5)
        if i < len(names) - 1: plt.setp(a.get_xticklabels(), visible=False)
        axs.append(a)
    xm = 0.5 * (mdates.date2num(t0) + mdates.date2num(t1))
    if args.hl_style == "bracket":                                                                  # a small bracket above the top panel, nothing over the data
        axs[0].annotate("", xy=(mdates.date2num(t0), 1.03), xytext=(mdates.date2num(t1), 1.03), xycoords=("data", "axes fraction"),
                        arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3", color="darkorange", lw=1.2, shrinkA=0, shrinkB=0))
    axs[0].annotate("NCAM", xy=(xm, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 9 if args.hl_style == "bracket" else 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="darkorange", fontweight="bold")
    axs[0].text(0.01, 0.95, letter, transform=axs[0].transAxes, va="top", ha="left", fontsize=10, fontweight="bold")
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); axs[-1].xaxis.set_major_locator(mdates.HourLocator())
    axs[-1].set_xlabel(f"UT on {t0:%d %b %Y} (hh:mm)", fontsize=8)
    return axs


def draw_keogram(a, fig, npz, args, letter, elev=90.0):
    res, axes, dts, meta = load_npz(npz)
    ax = args.axis if args.axis in axes else axes[0]
    dt = min(dts, key=lambda d: abs(d - 1.0))
    G = res[ax]
    img = G["Kd"][dt].T.copy(); img[~G["valid"], :] = np.nan
    dur = meta["T1"] - meta["T0"]
    h, m, sec = [int(x) for x in meta["ut_start"].split(":")]
    b0 = mdates.date2num(datetime.datetime(2000, 1, 1, h, m, sec)); xext = [b0, b0 + dur / 86400.0]
    nb = len(G["valid"]); nt = img.shape[1]
    xedges = b0 + np.arange(nt + 1) * (dur / nt) / 86400.0
    km = (ax == "y")
    if km:
        s_edges = slice_km_edges(nb, meta["off_x"], meta["nbins"], args.edge_mm, args.focal, elev, args.height)
        im = a.pcolormesh(xedges, s_edges, np.ma.masked_invalid(img), cmap=args.cmap, vmin=0, vmax=max(1.0, np.nanpercentile(img, 99.9)), shading="flat", rasterized=True)
        a.text(0.01, 0.03, f"assumed camera elevation {elev:g}\u00b0", transform=a.transAxes, fontsize=6.5, va="bottom", ha="left", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
    else:
        half = meta["R"] / 1000.0 if meta["R"] else G["su"]
        im = a.imshow(img, origin="lower", aspect="auto", cmap=args.cmap, vmin=0, vmax=max(1.0, np.nanpercentile(img, 99.9)), extent=[xedges[0], xedges[-1], -half, half], interpolation="nearest")
    cb = fig.colorbar(im, ax=a, pad=0.012, fraction=0.04); cb.ax.tick_params(labelsize=7)
    cb.set_label("photons per bin" + (" (aperture-corrected)" if meta["has_ap"] else ""), fontsize=8)
    a.xaxis_date(); a.tick_params(labelsize=7)
    if dur > 300:                                                                                    # long window: hh:mm, one tick a minute (or two)
        a.xaxis.set_major_locator(mdates.MinuteLocator(interval=1 if dur <= 720 else 2)); a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        tl = "hh:mm"
    else:
        a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S")); tl = "hh:mm:ss"
    if km and args.ylim:
        a.set_ylim(args.ylim[0], args.ylim[1])
    elif not args.no_trim:                                                                            # drop rows that lie outside the image ellipse at this slice
        if km:
            lo, hi = np.nanmin(s_edges), np.nanmax(s_edges)
            if G["valid"].any(): idx = np.nonzero(G["valid"])[0]; lo, hi = np.nanmin(s_edges[idx.min():idx.max() + 2]), np.nanmax(s_edges[idx.min():idx.max() + 2])
            a.set_ylim(lo, hi)
        else:
            nb = len(G["valid"]); ctr = np.linspace(-half, half, nb + 1); ctr = 0.5 * (ctr[1:] + ctr[:-1]); dy = 2 * half / nb
            if G["valid"].any(): a.set_ylim(ctr[G["valid"]].min() - dy / 2, ctr[G["valid"]].max() + dy / 2)
    a.set_ylabel(f"Position along {ax} ({'km' if (km or meta['R']) else 'sensor units'})", fontsize=8)
    a.set_xlabel(f"UT {meta['date']} ({tl})", fontsize=8)
    a.text(0.01, 0.97, letter, transform=a.transAxes, va="top", ha="left", fontsize=10, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))
    a.text(0.99, 0.97, f"dt = {dt:g} s", transform=a.transAxes, va="top", ha="right", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discrete", required=True, help="ladder.py data file for the discrete night (top row)")
    p.add_argument("--diffuse", required=True, help="ladder.py data file for the diffuse night (bottom row)")
    p.add_argument("--omni", required=True); p.add_argument("--omni-format", choices=["auto", "1min", "hourly"], default="auto")
    p.add_argument("--panels", nargs="+", choices=["AEAL", "Bz", "V", "SYMH"], default=["AEAL", "Bz"])
    p.add_argument("--hours-before", type=float, default=3.0); p.add_argument("--hours-after", type=float, default=3.0)
    p.add_argument("--axis", choices=["x", "y"], default="y")
    p.add_argument("--label-top", default="Discrete aurora (675 nm), 15 Mar 2021"); p.add_argument("--label-bottom", default="Diffuse aurora (UV-cut glass), 13 Mar 2021")
    p.add_argument("--hl-style", choices=["band", "edges", "bracket"], default="band", help="how the NCAM interval is marked on the OMNI panels")
    p.add_argument("--hl-alpha", type=float, default=0.35, help="opacity of the band (band style)")
    p.add_argument("--no-trim", action="store_true", help="keep the empty rows above/below the keogram")
    p.add_argument("--elev-discrete", type=float, default=90.0); p.add_argument("--elev-diffuse", type=float, default=90.0)
    p.add_argument("--height", type=float, default=110.0); p.add_argument("--focal", type=float, default=24.0); p.add_argument("--edge-mm", type=float, default=12.5)
    p.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--cmap", default="viridis"); p.add_argument("--fig-width", type=float, default=11.0); p.add_argument("--row-height", type=float, default=3.4)
    p.add_argument("--dpi", type=int, default=200); p.add_argument("--pdf", action="store_true"); p.add_argument("--out", required=True)
    A = p.parse_args()

    om = load_omni(A.omni, A.omni_format)
    print(f"OMNI: {om.attrs['fmt']} format, {om.index[0]} to {om.index[-1]}, {len(om)} rows")
    fig = plt.figure(figsize=(A.fig_width, A.row_height * 2 + 0.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.25], hspace=0.38, wspace=0.26)
    for row, (npz, label) in enumerate(((A.discrete, A.label_top), (A.diffuse, A.label_bottom))):
        _, _, _, meta = load_npz(npz)
        t0, t1 = segment_from_npz(meta)
        oax = draw_omni(gs[row, 0], fig, om, t0, t1, A, "(a)" if row == 0 else "(c)")
        oax[0].set_title(label, fontsize=9, loc="left", pad=14)
        kax = fig.add_subplot(gs[row, 1])
        draw_keogram(kax, fig, npz, A, "(b)" if row == 0 else "(d)", elev=(A.elev_discrete if row == 0 else A.elev_diffuse))
        rows = om.loc[t0:t1]
        if len(rows):
            print(f"{label}: NCAM {t0:%Y-%m-%d %H:%M:%S}-{t1:%H:%M:%S} UT -> AL {rows['AL'].mean():.0f} nT, AU {rows['AU'].mean():.0f} nT (mean over the interval)")
        else:                                                              # hourly OMNI: no sample inside a few minutes -> use the one that covers it
            r0 = om.loc[:t0].iloc[-1]
            print(f"{label}: NCAM {t0:%Y-%m-%d %H:%M:%S}-{t1:%H:%M:%S} UT -> hourly sample {r0.name:%H:%M}: AL {r0['AL']:.0f} nT, AU {r0['AU']:.0f} nT")
    fig.savefig(A.out + ".png", dpi=A.dpi, bbox_inches="tight")
    if A.pdf: fig.savefig(A.out + ".pdf", bbox_inches="tight")
    print("wrote", A.out + ".png")


if __name__ == "__main__":
    main()
