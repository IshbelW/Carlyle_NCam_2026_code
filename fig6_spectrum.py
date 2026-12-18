"""
fig5_spectrum.py -- Figure 5: pulsation spectrum of the aperture-corrected NCAM light curve (whole field, or a region of interest).

What it does
  1. counts all photons (or those inside a circular ROI) in bins of --bin seconds  (0.05 s -> Nyquist 10 Hz, as in your notebook);
  2. corrects each bin for the iris using the same measured-step method as ladder.py, and MASKS +/- --mask seconds around every iris step
     (a step in the rate would otherwise put power at every frequency);
  3. turns it into a fractional light curve  x = counts/mean - 1;
  4. Welch power spectrum from the gap-free stretches (--seg seconds per segment, Hann window, 50 % overlap) of the GOOD-SIGNAL SECTION
     (--section START END, UT hh:mm:ss; leave it out to use the whole window).  The section is re-normalised to its own mean;
  5. compares with the POISSON NOISE FLOOR  S0 = 2*dt/mean_counts_per_bin  (pure shot noise) of that section;
  6. spectrogram (time-frequency) of the whole window shown as log10(power / noise floor), so values above ~0.5 are well above shot noise.
  Output panels: (a) light curve, with the good-signal section boxed in olive green, (b) spectrogram,
                 (c) power spectrum of ONLY the boxed section, the whole panel outlined in the same olive green.
  The PA band (0.05-0.5 Hz) is shaded on (c).

Example (diffuse night, whole 10 minutes)
  python fig5_spectrum.py ~/ncam/data/13Mar_1045-1055_dim.npy --tstart 1912 --dur 600 --ut-start 10:45:00 --date "13 Mar 2021" \\
      --ut-date 2021-03-13 --aperture-csv ~/ncam/data/area_timeseries_day13.csv --time-offset 0.55 \\
      --section 10:52:59 10:54:20 --out ~/ncam/figs/fig5_diffuse

Options
  --roi CX CY RADIUS      use only photons inside this circle (sensor units) instead of the whole field
  --section START END     good-signal section (UT hh:mm:ss) that is boxed on (a) and whose spectrum is shown on (c)
  --bin 0.05              light-curve bin (s);  --seg 30   Welch segment length (s); frequency resolution = 1/seg
                          (the section is only ~81 s and iris steps inside it are masked, so use a shorter --seg, e.g. 20, if you get few segments)
  --spec-win 30 --spec-step 5   spectrogram window and step (s)
  --mask 0.3              seconds masked either side of each iris step
  --fmax 10               highest frequency drawn;  --fscale log|linear
  --fano 0.67             Fano factor of the whole-field counts (instrument_checks.py: dead time makes it ~0.67 on your nights; default 1 = pure Poisson).
                          For a ROI the script adjusts it automatically:  F_roi = 1 - p (1 - F), p = fraction of all photons inside the ROI.
  --no-bands              do not shade the PA band;   --pdf  --dpi 300
No aperture CSV?  Leave out --aperture-csv/--ut-date/--time-offset: the script then warns if the rate has step-like jumps.
Prints: the Poisson-floor check (measured high-frequency level / expected) and the strongest spectral peaks inside the PA band (frequency, period, power/floor, amplitude).
"""
import argparse, datetime
import numpy as np
from scipy import signal, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgba
from ladder import find_row, load_aperture, refine_edges, empirical_levels, aperture_factors

CH = 5_000_000
OLIVE = "#6B8E23"                    # olive green: the section box on (a) and the outline of panel (c)
PA_BAND = (0.05, 0.5)                # pulsating-aurora band (Hz)


def ut_seconds(txt):
    """'hh:mm:ss' or 'hh:mm:ss.s' -> seconds after 00:00 UT."""
    h, m, s = txt.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_counts(a, i0, i1, T0, nbin, binw, nfine, roi):
    """Photons per bin (ROI or whole field) and the all-photon count at 0.01 s (for timing the iris steps)."""
    cnt = np.zeros(nbin); fine = np.zeros(nfine)
    for i in range(i0, i1, CH):
        c = np.asarray(a[i:min(i + CH, i1)])
        t = c[:, 0]
        fine += np.bincount(np.clip(np.floor((t - T0) / 0.01).astype(np.int64), 0, nfine - 1), minlength=nfine)
        if roi:
            m = (c[:, 1] - roi[0]) ** 2 + (c[:, 2] - roi[1]) ** 2 <= roi[2] ** 2
            t = t[m]
        cnt += np.bincount(np.clip(np.floor((t - T0) / binw).astype(np.int64), 0, nbin - 1), minlength=nbin)
    return cnt, fine


def runs_of_finite(x):
    f = np.isfinite(x).astype(int)
    d = np.diff(np.concatenate([[0], f, [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def psd_window(seg, dt):
    n = len(seg); w = signal.windows.hann(n, sym=False)
    y = signal.detrend(seg, type="linear") * w
    X = np.fft.rfft(y)
    S = 2.0 * dt * np.abs(X) ** 2 / np.sum(w ** 2)
    return np.fft.rfftfreq(n, dt), S


def welch_gapped(x, dt, seg_s):
    n = int(round(seg_s / dt)); step = n // 2
    tot, K = None, 0
    for r0, r1 in runs_of_finite(x):
        for s0 in range(r0, r1 - n + 1, step):
            f, S = psd_window(x[s0:s0 + n], dt)
            tot = S if tot is None else tot + S; K += 1
    if K == 0:
        raise SystemExit("No gap-free stretch is long enough for --seg %g s.  Use a smaller --seg, a smaller --mask, or a window without iris steps." % seg_s)
    return f, tot / K, K


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file"); p.add_argument("--tstart", type=float, required=True); p.add_argument("--dur", type=float, required=True)
    p.add_argument("--ut-start", required=True); p.add_argument("--date", default="")
    p.add_argument("--section", nargs=2, default=None, metavar=("START", "END"), help="good-signal section, UT hh:mm:ss (boxed on (a); its spectrum is panel (c))")
    p.add_argument("--aperture-csv", default=None); p.add_argument("--ut-date", default=None); p.add_argument("--time-offset", type=float, default=0.0)
    p.add_argument("--roi", type=float, nargs=3, default=None, metavar=("CX", "CY", "R"))
    p.add_argument("--fano", type=float, default=1.0, help="Fano factor of the whole-field counts (1 = Poisson; ~0.67 with the NCAM dead time)")
    p.add_argument("--bin", type=float, default=0.05); p.add_argument("--seg", type=float, default=30.0)
    p.add_argument("--spec-win", type=float, default=30.0); p.add_argument("--spec-step", type=float, default=5.0)
    p.add_argument("--mask", type=float, default=0.3); p.add_argument("--fmax", type=float, default=10.0)
    p.add_argument("--fscale", choices=["log", "linear"], default="log"); p.add_argument("--no-bands", action="store_true")
    p.add_argument("--dpi", type=int, default=220); p.add_argument("--pdf", action="store_true"); p.add_argument("--out", required=True)
    A = p.parse_args()

    a = np.load(A.file, mmap_mode="r")
    nbin = int(A.dur // A.bin); T0 = A.tstart; T1 = T0 + nbin * A.bin; nfine = int(round((T1 - T0) / 0.01))
    i0, i1 = find_row(a, T0), find_row(a, T1)
    print(f"reading {i1 - i0:,} photons ...")
    cnt, fine = read_counts(a, i0, i1, T0, nbin, A.bin, nfine, A.roi)
    h, m_, s_ = [int(x) for x in A.ut_start.split(":")]; ut0 = h * 3600 + m_ * 60 + s_

    fac = np.ones(nbin)
    if A.aperture_csv:
        ts, Ar = load_aperture(A.aperture_csv, A.ut_date)
        edges, rows, ratios = refine_edges(ts, Ar, fine, 0.01, ut0, A.time_offset, T1 - T0, 1.5, 0.3, 0.15, 0.02)
        Ar_use = empirical_levels(Ar, ratios)
        fm, Aref, steps = aperture_factors(ts, Ar_use, ut0, T1 - T0, [A.bin], {A.bin: nbin}, A.time_offset, "max", 1.0, 2.0, edges=edges, fine_guard=A.mask)
        fac = fm[A.bin]
        print(f"iris: {len(rows)} step(s) in the window; {int(np.isnan(fac).sum())} of {nbin} bins masked (+/-{A.mask:g} s around each step)")
    else:
        r1 = fine[:len(fine) // 50 * 50].reshape(-1, 50).mean(1); jump = np.abs(np.diff(r1)) / np.maximum(r1[:-1], 1)
        if jump.size and jump.max() > 0.10: print(f"WARNING: the count rate jumps by {100 * jump.max():.0f}% within 0.5 s somewhere: an iris step? pass --aperture-csv or choose a window without one")
    y = cnt * fac                                                    # aperture-corrected counts per bin (NaN where masked)
    good = np.isfinite(y)
    xfrac = y / np.nanmean(y) - 1.0
    def floor_level(ia, ib):
        """Raw counts per bin, effective Fano factor and Poisson floor S0 for bins ia:ib."""
        nb_ = float(np.mean(cnt[ia:ib][np.isfinite(y[ia:ib])]))              # raw counts per bin: sets the Poisson floor
        fa, fb = int(round(ia * A.bin / 0.01)), int(round(ib * A.bin / 0.01))
        pf = float(cnt[ia:ib].sum() / max(fine[fa:fb].sum(), 1.0)) if A.roi else 1.0
        Fe = 1.0 - pf * (1.0 - A.fano)                                       # a random subset of a regular stream is closer to Poisson
        return nb_, Fe, 2.0 * A.bin / nb_ * Fe
    nbar_all, Feff_all, S0_all = floor_level(0, nbin)                        # whole window: used for the spectrogram only

    # ---- good-signal section (panel c) ----
    if A.section:
        t0s, t1s = ut_seconds(A.section[0]) - ut0, ut_seconds(A.section[1]) - ut0
        if not (0.0 <= t0s < t1s <= nbin * A.bin):
            raise SystemExit(f"--section {A.section[0]}-{A.section[1]} lies outside the window (UT {A.ut_start} + {nbin * A.bin:g} s)")
        ia, ib = int(round(t0s / A.bin)), int(round(t1s / A.bin))
    else:
        t0s, t1s, ia, ib = 0.0, nbin * A.bin, 0, nbin
    ysec = y[ia:ib]
    xsec = ysec / np.nanmean(ysec) - 1.0                                     # fractional light curve of the section, relative to its OWN mean
    nbar, Feff, S0 = floor_level(ia, ib)
    f, S, K = welch_gapped(xsec, A.bin, A.seg)
    dof = 2.0 * K / 1.056                                                    # ~ effective dof, Hann with 50 % overlap
    sel = f > 0
    hi = (f > 1.0) & (f < 0.9 * f[-1])
    sec_txt = f"{A.section[0]}-{A.section[1]} UT" if A.section else "whole window"
    print(f"panel (c) spectrum: {sec_txt} ({ib - ia} bins = {(ib - ia) * A.bin:g} s)")
    print(f"noise floor uses Fano factor {Feff:.2f}" + (" (pure Poisson)" if abs(Feff - 1) < 1e-9 else "") + f"\nPoisson-floor check: median PSD at 1-9 Hz / expected shot-noise level = {np.median(S[hi]) / (S0 * stats.chi2.ppf(0.5, dof) / dof):.2f}  (1.0 = pure shot noise)")
    print(f"mean raw counts per bin {nbar:.0f} ({nbar / A.bin:.0f} /s); {K} Welch segments of {A.seg:g} s; frequency resolution {1 / A.seg:.3f} Hz")

    pk, _ = signal.find_peaks(S)
    pk = [i for i in pk if PA_BAND[0] <= f[i] <= PA_BAND[1]]
    enbw = 1.5 / A.seg
    print(f"strongest peaks in the PA band ({PA_BAND[0]:g}-{PA_BAND[1]:g} Hz):" if pk else f"no spectral peak in the PA band ({PA_BAND[0]:g}-{PA_BAND[1]:g} Hz)")
    for i in sorted(pk, key=lambda i: -S[i])[:6]:
        amp = np.sqrt(max(S[i] - S0, 0) * 2 * enbw)
        print(f"   f = {f[i]:.3f} Hz   period {1 / f[i]:.2f} s   power/floor = {S[i] / S0:.1f}   fractional amplitude ~ {100 * amp:.2f} %")

    # ---- spectrogram ----
    nw = int(round(A.spec_win / A.bin)); st = max(1, int(round(A.spec_step / A.bin)))
    tc, SP = [], []
    for s0 in range(0, nbin - nw + 1, st):
        seg = xfrac[s0:s0 + nw]
        if np.isfinite(seg).all():
            ff, SS = psd_window(seg, A.bin); tc.append((s0 + nw / 2) * A.bin); SP.append(SS)
    SP = np.array(SP); tc = np.array(tc)

    # ---- figure ----
    base = mdates.date2num(datetime.datetime(2000, 1, 1)) + ut0 / 86400.0
    fig = plt.figure(figsize=(10.5, 7.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 2.3], width_ratios=[2.6, 1], hspace=0.12, wspace=0.05)
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0); a2 = fig.add_subplot(gs[1, 1], sharey=a1)
    tt = (np.arange(nbin) + 0.5) * A.bin
    k1 = int(round(1.0 / A.bin)); n1 = nbin // k1
    lc1 = np.nanmean(xfrac[:n1 * k1].reshape(n1, k1), axis=1) * 100
    a0.plot(base + (np.arange(n1) + 0.5) / 86400.0, lc1, color="k", lw=0.7)
    a0.set_ylabel("Light curve\n(% of mean, 1 s)", fontsize=8); a0.tick_params(labelsize=7, labelbottom=False); a0.grid(alpha=0.25, lw=0.4)
    a0.text(0.005, 0.93, "(a)", transform=a0.transAxes, va="top", fontsize=10, fontweight="bold")
    if A.section:                                                    # box the good-signal section on (a)
        a0.add_patch(Rectangle((base + t0s / 86400.0, 0.04), (t1s - t0s) / 86400.0, 0.92, transform=a0.get_xaxis_transform(), facecolor=to_rgba(OLIVE, 0.15),
                               edgecolor=OLIVE, lw=1.8, zorder=5, clip_on=False))
    fscale = A.fscale
    if len(tc):
        ratio = np.log10(SP[:, (ff > 0)] / S0_all)
        tedge = np.concatenate([tc - A.spec_step / 2, [tc[-1] + A.spec_step / 2]])
        fcen = ff[ff > 0]; fedge = np.concatenate([[fcen[0] - (fcen[1] - fcen[0]) / 2], 0.5 * (fcen[1:] + fcen[:-1]), [fcen[-1] + (fcen[-1] - fcen[-2]) / 2]])
        fedge[0] = max(fedge[0], 1e-3)
        pm = a1.pcolormesh(base + tedge / 86400.0, fedge, ratio.T, cmap="viridis", vmin=0, vmax=max(0.5, np.nanpercentile(ratio, 99.5)), shading="flat")
        cb = fig.colorbar(pm, ax=[a1, a2], location="bottom", fraction=0.04, pad=0.16, aspect=40)
        cb.set_label("spectrogram: log$_{10}$(power / Poisson floor)", fontsize=8); cb.ax.tick_params(labelsize=7)
    else:
        a1.text(0.5, 0.5, "no gap-free window long enough for the spectrogram", transform=a1.transAxes, ha="center")
    a1.set_ylabel("Frequency (Hz)", fontsize=8); a1.tick_params(labelsize=7)
    a1.xaxis_date(); a1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S")); a1.set_xlim(base, base + (T1 - T0) / 86400.0)
    a1.set_xlabel(f"UT {A.date} (hh:mm:ss)", fontsize=8)
    a1.text(0.005, 0.97, "(b)", transform=a1.transAxes, va="top", fontsize=10, fontweight="bold", color="white")
    a2.loglog(S[sel], f[sel], color="k", lw=0.9, label="measured")
    a2.axvline(S0, color="tab:blue", ls="--", lw=1.0, label="shot-noise floor" + (f" (F = {Feff:.2f})" if abs(Feff - 1) > 1e-9 else ""))
    a2.set_xlabel("Power (fraction$^2$ Hz$^{-1}$)", fontsize=8); a2.tick_params(labelsize=7, labelleft=False); a2.grid(alpha=0.25, lw=0.4)
    a2.legend(fontsize=6.5, loc="lower left", frameon=True)
    a2.text(0.03, 0.97, "(c)", transform=a2.transAxes, va="top", fontsize=10, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    fmin = max(1.0 / A.seg * 0.8, 1e-3)
    a1.set_ylim(fmin, min(A.fmax, f[-1])); a1.set_yscale(fscale)
    if fscale == "linear": a1.set_ylim(0, min(A.fmax, f[-1]))
    if A.section:                                                    # outline the whole of panel (c) in the section colour
        for sp in a2.spines.values(): sp.set_edgecolor(OLIVE); sp.set_linewidth(2.2)
        a2.set_title(sec_txt, fontsize=7.5, color=OLIVE, loc="center")
    if not A.no_bands:
        for (lo, hi_, nm, col) in ((PA_BAND[0], PA_BAND[1], "PA", "tab:green"),):
            for a_ in (a2,):
                a_.axhspan(lo, hi_, color=col, alpha=0.10, lw=0)
            if lo < a1.get_ylim()[1] and hi_ > a1.get_ylim()[0]:
                ymid = np.sqrt(max(lo, a1.get_ylim()[0]) * min(hi_, a1.get_ylim()[1])) if fscale == "log" else 0.5 * (max(lo, a1.get_ylim()[0]) + min(hi_, a1.get_ylim()[1]))
                a2.text(0.985, ymid, nm, transform=a2.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=col, fontweight="bold")
    roi_txt = f"ROI r = {A.roi[2]:.0f} at ({A.roi[0]:.0f}, {A.roi[1]:.0f})" if A.roi else "whole field"
    a0.set_title(f"{A.date}: {roi_txt}; bin {A.bin:g} s, segment {A.seg:g} s", fontsize=8.5, loc="left")
    fig.savefig(A.out + "_spectrum.png", dpi=A.dpi, bbox_inches="tight")
    if A.pdf: fig.savefig(A.out + "_spectrum.pdf", bbox_inches="tight")
    np.savez_compressed(A.out + "_spectrum_data.npz", f=f, S=S, S0=S0, K=K, bin=A.bin, seg=A.seg, section=np.array(A.section if A.section else ["", ""]))
    print("wrote", A.out + "_spectrum.png")


if __name__ == "__main__":
    main()
