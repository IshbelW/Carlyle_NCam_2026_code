"""
fig7_dtmin.py -- Figure 7: the shortest usable integration time dt_min versus the photon rate per bin.

Method
  * take the same keogram slice as ladder.py (slice at x offset --*-off bins, position along y, 260 bins) from the REAL photon list;
  * "auroral pixels" = the brightest 10 % of the 10 s pixels (as in ladder.py);
  * make the dimmer aurora that a fainter display would give by randomly THINNING the photons (keep each with probability p);
  * for each p and each dt measure the mean photons per auroral bin  lambda(dt) = rate x dt  (raw counts, no aperture correction);
  * dt_min for a Poisson signal-to-noise ratio SNR is the dt where lambda = SNR^2 (SNR = sqrt(lambda)); read off the measured lambda(dt) by
    interpolation, and by exact extrapolation (lambda is proportional to dt) where it falls outside the dt grid;
  * repeat for single bins (1x1) and for 5x5 blocks (a 5-wide slice, 5-bin running sum), which gain 25x the photons.
Points are measured on the real data (p = 1 filled, thinned open); the grey lines are the Poisson prediction dt_min = SNR^2 / rate.

DETECTOR CEILING (--max-rate, default 2e6 1e6 photons/s over the whole field): the automatic iris holds the whole-field rate near 0.6 Mphotons/s to protect the
tube.  If the iris were not limiting and the same scene were simply made brighter, the camera could count up to its ceiling:
   2e6 counts/s   Thompson (2013), slide 14, "Basic NCam performance"  (the specification; also in your skeleton)
   ~1e6 photons/s Thompson (2013), slides 18 and 51, "current sensor limited to ~1 million detected photons per second"  (practical limit)
The script scales each night's measured rate per pixel by (ceiling / that night's whole-field rate) and draws the result (vertical lines; diamonds mark
dt_min at the first ceiling).  ASSUMPTIONS: the whole scene brightens uniformly (same spatial pattern); the ceiling applies to the whole-field rate.  A
concentrated arc would put more of the budget on its brightest pixels, and a local limit of the delay-line anode could be lower; neither is known here.
Use --max-rate with no numbers to omit.

Example (both nights; the discrete window is the whole file, the diffuse the 10:50-10:55 slice used in the ladders)
  python fig7_dtmin.py --discrete ~/ncam/data/15Mar_0758-0802_bright_beads.npy --discrete-window 6140 240 --discrete-off 20 \\
      --diffuse ~/ncam/data/13Mar_1045-1055_dim.npy --diffuse-window 2212 300 --diffuse-off 60 \\
      --cx 8538 --cy 8495 --a 6235 --b 5697 --out ~/ncam/figs/fig7

Options: --max-rate 2e6 1e6  ceiling(s) in photons/s over the whole field (first one gets the diamonds);
         --thin 1 0.5 0.25 0.1 0.05 0.02   thinning factors;  --dts 0.0125 0.025 ...  the dt grid;  --snr 1 3 5  curves;
         --ref-dts 0.05 0.025  dashed lines for your earlier by-eye limits (give --ref-dts with NO numbers to draw none);  --nbins 260  --top 0.10  --seed 1  --pdf --dpi 300
Writes PREFIX_dtmin.png and PREFIX_dtmin.csv (every measured number).
--measured-only   use only the measured photon lists (no thinning), and write exactly --out as the PNG if --out ends in .png (CSV beside it).
"""
import argparse, csv
import numpy as np
from scipy.ndimage import convolve1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ladder import find_row

CH = 5_000_000


def gather_strip(a, i0, i1, T0, cx, cy, ax_, ay_, nb, off, wmax=5):
    """Photons in the (wmax-wide) slice: returns time (s from T0), position bin j, and a flag for the single-bin-wide core."""
    su, sv = ay_, ax_; binw, binv = 2 * su / nb, 2 * sv / nb
    vcen = cx + off * binv
    T, J, C = [], [], []
    for i in range(i0, i1, CH):
        c = np.asarray(a[i:min(i + CH, i1)]); t, v, u = c[:, 0], c[:, 1], c[:, 2]
        s = (np.abs(v - vcen) < 0.5 * wmax * binv) & (u >= cy - su) & (u < cy + su)
        T.append(t[s] - T0); J.append(np.clip(((u[s] - (cy - su)) / binw).astype(np.int32), 0, nb - 1)); C.append(np.abs(v[s] - vcen) < 0.5 * binv)
    t = np.concatenate(T); j = np.concatenate(J); core = np.concatenate(C)
    ub = cy - su + (np.arange(nb) + 0.5) * binw
    valid = ((ub - cy) / su) ** 2 + ((vcen - cx) / sv) ** 2 <= 1
    return t, j, core, valid


def hist(t, j, dt, nt, nb):
    k = np.clip(np.floor(t / dt).astype(np.int64), 0, nt - 1)
    return np.bincount(k * nb + j, minlength=nt * nb).reshape(nt, nb)


def measure(name, path, T0, dur, off, A, rng):
    a = np.load(path, mmap_mode="r")
    i0, i1 = find_row(a, T0), find_row(a, T0 + dur)
    print(f"[{name}] reading {i1 - i0:,} photons ...")
    t, j, core, valid0 = gather_strip(a, i0, i1, T0, A.cx, A.cy, A.a, A.b, A.nbins, off)
    ref = 10.0; nref = int(dur // ref)
    out = []
    for kind in ("raw", "block5"):
        tt, jj = (t[core], j[core]) if kind == "raw" else (t, j)
        keep0 = tt < nref * ref; tt, jj = tt[keep0], jj[keep0]
        def prep(K): return convolve1d(K.astype(float), np.ones(5), axis=1, mode="constant") if kind == "block5" else K.astype(float)
        valid = convolve1d(valid0.astype(float), np.ones(5), mode="constant") >= 4.5 if kind == "block5" else valid0
        K10 = prep(hist(tt, jj, ref, nref, A.nbins))
        M = (K10 >= np.percentile(K10[:, valid], 100 * (1 - A.top))) & valid[None, :]
        for p in A.thin:
            sel = np.ones(len(tt), bool) if p >= 1 else rng.random(len(tt)) < p
            lam = []
            for dt in A.dts:
                nt = int(round(nref * ref / dt)); K = prep(hist(tt[sel], jj[sel], dt, nt, A.nbins))
                idx = np.minimum(np.floor(np.arange(nt) * dt / ref).astype(int), nref - 1)
                lam.append(K[M[idx]].mean())
            lam = np.array(lam); rate = float(np.median(lam / np.array(A.dts)))
            dtmin = {}
            for s in A.snr:
                tgt = s ** 2                                   # lambda is proportional to dt, so values beyond the grid are extrapolated exactly
                if lam.min() <= tgt <= lam.max():
                    dtmin[s] = float(np.exp(np.interp(np.log(tgt), np.log(lam), np.log(A.dts))))
                elif tgt < lam.min():
                    dtmin[s] = float(A.dts[0] * tgt / lam[0])
                else:
                    dtmin[s] = float(A.dts[-1] * tgt / lam[-1])
            out.append(dict(night=name, kind=kind, p=p, rate=rate, lam=lam, dtmin=dtmin, Rtot=(i1 - i0) / dur))
            print(f"   {kind:6s} p={p:<5g} rate/bin = {rate:10.3f} /s   dt_min: " + "  ".join(f"SNR{s:g}: {dtmin[s]:.4g} s" for s in A.snr))
    return out


def sci(x):
    e = int(np.floor(np.log10(x))); m = x / 10 ** e
    return (f"{m:g}$\\times$10$^{{{e}}}$")


MEAS_ONLY = False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--discrete"); p.add_argument("--discrete-window", type=float, nargs=2, metavar=("TSTART", "DUR")); p.add_argument("--discrete-off", type=int, default=20)
    p.add_argument("--diffuse"); p.add_argument("--diffuse-window", type=float, nargs=2, metavar=("TSTART", "DUR")); p.add_argument("--diffuse-off", type=int, default=60)
    p.add_argument("--cx", type=float, required=True); p.add_argument("--cy", type=float, required=True)
    p.add_argument("--a", type=float, required=True); p.add_argument("--b", type=float, required=True)
    p.add_argument("--thin", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1, 0.05, 0.02])
    p.add_argument("--measured-only", action="store_true", help="measured data only: no thinning (same as --thin 1)")
    p.add_argument("--panel", choices=["both", "block5", "raw"], default="both", help="which panel(s) to plot: both, block5 (5x5 blocks only) or raw (single bins only)")
    p.add_argument("--dts", type=float, nargs="+", default=[0.0125, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
    p.add_argument("--snr", type=float, nargs="+", default=[1.0, 3.0, 5.0]); p.add_argument("--ref-dts", type=float, nargs="*", default=[0.05, 0.025])
    p.add_argument("--max-rate", type=float, nargs="*", default=[2.0e6, 1.0e6], help="detector ceiling(s), photons/s over the whole field (no numbers = omit)")
    p.add_argument("--nbins", type=int, default=260); p.add_argument("--top", type=float, default=0.10); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dpi", type=int, default=220); p.add_argument("--pdf", action="store_true"); p.add_argument("--out", required=True)
    A = p.parse_args()
    global MEAS_ONLY
    MEAS_ONLY = bool(A.measured_only)
    if MEAS_ONLY: A.thin = [1.0]
    if A.out.lower().endswith(".png"): png_path, csv_path, pdf_path = A.out, A.out[:-4] + ".csv", A.out[:-4] + ".pdf"
    else: png_path, csv_path, pdf_path = A.out + "_dtmin.png", A.out + "_dtmin.csv", A.out + "_dtmin.pdf"
    rng = np.random.default_rng(A.seed)
    A.dts = sorted(A.dts)

    runs = []
    if A.discrete: runs += measure("discrete", A.discrete, A.discrete_window[0], A.discrete_window[1], A.discrete_off, A, rng)
    if A.diffuse: runs += measure("diffuse", A.diffuse, A.diffuse_window[0], A.diffuse_window[1], A.diffuse_off, A, rng)
    limits = []                                                   # (night, kind, ceiling, rate_at_ceiling, {snr: dt_min})
    for r in [r for r in runs if r["p"] >= 1]:
        for L in A.max_rate:
            rl = r["rate"] * L / r["Rtot"]
            limits.append((r["night"], r["kind"], L, rl, {s_: s_ ** 2 / rl for s_ in A.snr}, r["Rtot"]))
    if limits:
        print("\nat the detector ceiling (same scene scaled up uniformly):")
        for night, kind, L, rl, dm, Rt in limits:
            print(f"   {night:8s} {kind:6s} ceiling {L:.2g}/s (now {Rt:,.0f}/s, x{L / Rt:.2f}): rate/bin {rl:9.1f} /s   dt_min: " + "  ".join(f"SNR{s_:g}: {dm[s_]:.4g} s" for s_ in A.snr))
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["night", "bin_type", "thinning_p", "photons_per_s_per_bin"] + [f"dt_min_SNR{s:g}_s" for s in A.snr])
        for r in runs: w.writerow([r["night"], r["kind"], r["p"], f"{r['rate']:.5g}"] + [f"{r['dtmin'][s]:.5g}" for s in A.snr])
        for night, kind, L, rl, dm, Rt in limits: w.writerow([night, kind, f"ceiling_{L:.3g}", f"{rl:.5g}"] + [f"{dm[s_]:.5g}" for s_ in A.snr])

    kinds_sel = ("raw", "block5") if A.panel == "both" else (A.panel,)
    names = {"raw": "single 1 x 1 bins", "block5": "5 x 5 blocks"}
    titles = ({"raw": "(a) single 1 x 1 bins", "block5": "(b) 5 x 5 blocks"} if A.panel == "both" else names)
    fig, axs = plt.subplots(1, len(kinds_sel), figsize=(10.5 if len(kinds_sel) == 2 else 5.8, 4.4), sharey=True, gridspec_kw=dict(wspace=0.06))
    axs = np.atleast_1d(axs)
    style = {"discrete": ("o", "tab:blue"), "diffuse": ("s", "tab:red")}
    allr = [r["rate"] for r in runs if r["kind"] in kinds_sel] + [l[3] for l in limits if l[1] in kinds_sel]; lo, hi = min(allr) / 2, max(allr) * 2
    rr = np.geomspace(lo, hi, 50)
    for k, (ax, kind) in enumerate(zip(axs, kinds_sel)):
        ttl = titles[kind]
        rk = [r for r in runs if r["kind"] == kind]
        for s, ls in zip(A.snr, (":", "--", "-")[:len(A.snr)]):
            ax.plot(rr, s ** 2 / rr, color="0.5", ls=ls, lw=1.0, label=f"Poisson SNR = {s:g}")
        for d in A.ref_dts: ax.axhline(d, color="tab:green", lw=0.7, ls="-.", alpha=0.7)
        for night, (mk, col) in style.items():
            for s, fillstyle in zip(A.snr, ("full", "full", "full")):
                pts = [(r["rate"], r["dtmin"][s], r["p"]) for r in rk if r["night"] == night and np.isfinite(r["dtmin"][s])]
                if not pts: continue
                x_, y_, p_ = map(np.array, zip(*pts))
                alpha = {A.snr[0]: 0.45, A.snr[1] if len(A.snr) > 1 else A.snr[0]: 0.75}.get(s, 1.0)
                ax.scatter(x_, y_, marker=mk, s=22, facecolors="none", edgecolors=col, alpha=alpha, lw=0.9)
                full = p_ >= 1
                ax.scatter(x_[full], y_[full], marker=mk, s=42, color=col, edgecolors="k", lw=0.6, zorder=5, alpha=alpha)
        for night, kd, L, rl, dm, Rt in limits:                 # the detector ceiling for each night
            if kd != kind: continue
            col = style[night][1]; first = (L == A.max_rate[0])
            ax.axvline(rl, color=col, ls="-" if first else ":", lw=1.1, alpha=0.75)
            if first:
                for s_ in A.snr: ax.scatter([rl], [dm[s_]], marker="D", s=40, facecolors="white", edgecolors=col, lw=1.4, zorder=6)
                ax.text(rl * 0.93, 0.97, f"{night}: ceiling {sci(L)} /s", rotation=90, transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=6.5, color=col)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_title(ttl, fontsize=9, loc="left"); ax.grid(alpha=0.25, lw=0.4, which="both")
        ax.set_xlabel(("Photon rate per auroral 5 x 5 block (photons s$^{-1}$)" if A.panel == "block5" else "Photon rate per auroral bin (photons s$^{-1}$)"), fontsize=8.5); ax.tick_params(labelsize=7.5)
    axs[0].set_ylabel("dt$_{min}$ (s)", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="o", color="tab:blue", ls="", mfc="tab:blue", mec="k", label=("discrete night (measured)" if MEAS_ONLY else "discrete night (filled: measured; open: thinned)")),
          Line2D([], [], marker="s", color="tab:red", ls="", mfc="tab:red", mec="k", label=("diffuse night (measured)" if MEAS_ONLY else "diffuse night")),
          ]
    if A.ref_dts: h += [Line2D([], [], color="tab:green", ls="-.", lw=0.7, label="earlier by-eye limits (" + ", ".join(f"{d:g}" for d in A.ref_dts) + " s)")]
    if limits:
        h += [Line2D([], [], color="0.3", ls="-", lw=1.1, label=f"detector ceiling {sci(A.max_rate[0])} /s (spec): diamonds = dt$_{{min}}$ there")]
        if len(A.max_rate) > 1: h += [Line2D([], [], color="0.3", ls=":", lw=1.1, label=f"ceiling {sci(A.max_rate[1])} /s (practical)")]
    axs[0].legend(handles=h, fontsize=6.5, loc="lower left", frameon=True)
    fig.savefig(png_path, dpi=A.dpi, bbox_inches="tight")
    if A.pdf: fig.savefig(pdf_path, bbox_inches="tight")
    print("wrote", png_path, "and", csv_path)


if __name__ == "__main__":
    main()
