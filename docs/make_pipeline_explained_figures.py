#!/usr/bin/env python3
"""Figures for docs/pipeline_explained.tex. Run from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from make_full_physics_plots import run_cube
from p1d.box3d import fgpa_flux_box, gaussian_box, growth_rate
from p1d.fgpa_field import (calibrate_mean_flux, flux_contrast, lognormal_density,
                            optical_depth_unit, transmitted_flux)
from p1d.flux import velocity_per_mpch
from p1d.jeans import with_jeans
from p1d.matter_table import TabulatedMatterPower
from p1d.projection import project_p1d
from p1d.skewers import generate_gaussian_skewers, rfft_modes

OUT = ROOT / "docs" / "explained_figures"
Z, OM, OB, H, NS, AS = 3.0, 0.31, 0.049, 0.67, 0.965, 2.1e-9
V = float(velocity_per_mpch(Z, OM, H))
PURPLE, ORANGE, GREEN, GRAY = "#534AB7", "#C2491D", "#1D7A5C", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 8, "axes.titlesize": 9})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None}, dpi=200)
    plt.close(fig)
    print("wrote", name)


def tables():
    t = TabulatedMatterPower.from_eisenstein_hu(Z, NS, AS, OM, OB, H, kmin=1e-3, kmax=120.0, n_k=4000)
    return t, with_jeans(t, 0.1)


def saturation():
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5))
    tau = np.linspace(0, 6, 300)
    ax[0].plot(tau, np.exp(-tau), c=ORANGE, lw=1.8)
    ax[0].axvspan(3, 6, color=GRAY, alpha=0.15, lw=0)
    ax[0].text(4.5, 0.55, "saturated:\nalready black", ha="center", fontsize=8)
    ax[0].set(xlabel=r"optical depth $\tau$", ylabel=r"flux $F=e^{-\tau}$", xlim=(0, 6), ylim=(0, 1.02))
    d = np.geomspace(0.03, 20, 400)
    for g, c, ls in ((1.0, GRAY, "--"), (1.5, ORANGE, "-"), (1.6, PURPLE, ":")):
        ax[1].semilogx(d, np.exp(-0.91 * d ** (2 - 0.7 * (g - 1))), c=c, ls=ls, lw=1.6, label=rf"$\gamma={g}$")
    ax[1].axvline(1, c=GRAY, lw=0.6)
    ax[1].text(0.035, 0.12, "empty regions:\nlight passes", fontsize=8)
    ax[1].text(20, 0.33, "dense regions:\nlight blocked", fontsize=8, ha="right")
    ax[1].set(xlabel=r"gas density $\Delta$ (1 = average)", ylabel="flux $F$", ylim=(0, 1.02))
    ax[1].legend(loc="upper right", fontsize=7.5)
    save(fig, "saturation")


def what_power_means():
    n = 1024
    rng = np.random.default_rng(5)
    k = np.arange(1, 200)
    x = np.arange(n) / n
    phase, other = rng.uniform(0, 2 * np.pi, k.size), rng.uniform(0, 2 * np.pi, k.size)

    def field(slope, ph):
        y = (np.sqrt(k**slope)[:, None] * np.cos(2 * np.pi * k[:, None] * x + ph[:, None])).sum(0)
        return y / y.std()

    fig, ax = plt.subplots(3, 1, figsize=(6.4, 3.7), sharex=True, sharey=True)
    for a, (y, c, t) in zip(ax, [
        (field(-3.0, phase), PURPLE, "Most power at small $k$: broad, smooth structures"),
        (field(-1.0, phase), ORANGE, "More power at large $k$: the same broad shapes plus fine detail"),
        (field(-1.0, other), GREEN, "Same power as the middle panel, different random phases")]):
        a.plot(x, y, c=c, lw=0.9)
        a.set_title(t, loc="left")
        a.set_xticks([])
        a.set_ylabel(r"$\delta$")
    save(fig, "power_meaning")


def matter_power(raw, jeans):
    k = np.geomspace(2e-3, 60, 500)
    base = raw(k)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax[0].loglog(k, base, c=PURPLE, lw=1.6, label="linear matter power")
    ax[0].loglog(k, jeans(k), c=ORANGE, lw=1.6, ls="--", label="with Jeans smoothing")
    ax[0].axvspan(1e-3 * V, 0.02 * V, color=GREEN, alpha=0.15, lw=0)
    ax[0].text(np.sqrt(1e-3 * 0.02) * V, 1.5e3, "$k_\\parallel$ range of\n$P_{1D}$ data", ha="center", fontsize=7.5)
    ax[0].set(xlabel=r"$k$ [$h$/Mpc]", ylabel=r"$P(k)$ [(Mpc/$h)^3$]", ylim=(1e-5, 1e4))
    ax[0].legend(loc="lower left", fontsize=7.5)
    ax[1].semilogx(k, raw(k, As=1.1 * AS) / base, c=PURPLE, lw=1.6, label="$A_s$ up 10%: everything rises")
    ax[1].semilogx(k, raw(k, ns=NS + 0.02) / base, c=ORANGE, lw=1.6, label="$n_s$ up 0.02: tilts")
    ax[1].semilogx(k, jeans(k) / base, c=GRAY, lw=1.6, ls="--", label="Jeans: small scales fall")
    ax[1].set(xlabel=r"$k$ [$h$/Mpc]", ylabel="ratio to default", ylim=(0.6, 1.4))
    ax[1].legend(loc="upper left", fontsize=7.5)
    save(fig, "matter_power")


def projection_weight(jeans):
    k = np.geomspace(0.1, 60, 6000)
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    for ks, c in ((0.002, PURPLE), (0.02, ORANGE)):
        kp = ks * V
        s = k >= kp
        w = k[s] ** 2 * (1 + 1.4 * (kp / k[s]) ** 2) ** 2 * jeans(k[s])
        cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(np.log(k[s])))])
        w = w / cum[-1]
        ax.semilogx(k[s], w, c=c, lw=1.7, label=rf"$k_\parallel={ks}$ s/km ({kp:.2f} $h$/Mpc)")
        ax.plot([kp, kp], [0, w[0]], c=c, lw=1, ls=":")
        print("half of the P1D integral at k_par=%.3f h/Mpc comes from k above %.2f" % (kp, np.interp(0.5, cum / cum[-1], k[s])))
    ax.set(xlabel=r"3D wavenumber $k$ [$h$/Mpc]", ylabel=r"share of $P_{1D}$ per $\ln k$", ylim=(0, None))
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "projection_weight")


def one_line(jeans):
    # The same steps as run_fgpa_skewers, kept separate so each stage can be drawn.
    k = rfft_modes(40.0, 512)
    q = np.geomspace(jeans.kmin, jeans.kmax, 8192)
    target = np.zeros_like(k)
    target[1:] = project_p1d(k[1:], q, jeans(q))
    delta = generate_gaussian_skewers(target, 40.0, 512, 1024, seed=11)
    dens = lognormal_density(delta)
    unit = optical_depth_unit(dens, 1.5)
    amp = calibrate_mean_flux(unit, 0.696)
    tau = amp * unit
    flux = transmitted_flux(unit, amp)
    contrast = flux_contrast(flux)
    i = 3
    x = (np.arange(512) + 0.5) * 40 / 512
    fig, ax = plt.subplots(4, 1, figsize=(6.4, 5.0), sharex=True)
    peak = int(np.argmax(delta[i]))
    for a, y, c, l in zip(ax, (delta, dens, tau, flux), (PURPLE, PURPLE, ORANGE, ORANGE), (r"$\delta_G$", r"$\Delta$", r"$\tau$", "$F$")):
        a.plot(x, y[i], c=c, lw=1.1)
        a.set_ylabel(l)
        a.axvspan(x[peak] - 0.5, x[peak] + 0.5, color=GRAY, alpha=0.2, lw=0)
    ax[1].set_yscale("log")
    ax[2].set_yscale("log")
    ax[2].axhline(1, c=GRAY, lw=0.6, ls="--")
    ax[3].set(xlabel=r"position [Mpc/$h$]", ylim=(-0.03, 1.05), xlim=(0, 40))
    fig.align_ylabels()
    save(fig, "one_line")
    print("shaded peak: delta %.2f Delta %.2f tau %.2f F %.2g" % tuple(v[i, peak] for v in (delta, dens, tau, flux)))

    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
    amps = np.geomspace(0.03, 10, 40)
    ax[0].semilogx(amps, [np.exp(-a * unit).mean() for a in amps], c=ORANGE, lw=1.7)
    ax[0].plot([amps[0], amp, amp], [0.696, 0.696, 0], c=GRAY, lw=0.9, ls="--")
    ax[0].plot(amp, 0.696, "o", c=PURPLE, ms=5)
    ax[0].set(xlabel="amplitude $A$", ylabel=r"mean flux $\langle F\rangle$", ylim=(0, 1), title="Tuning $A$ to the observed mean flux")
    k = k / V
    s = (k > 0) & (k < 0.04)
    power = (40 / 512) ** 2 / 40 * np.abs(np.fft.rfft(contrast, axis=-1)) ** 2 * V
    for m, c, lw in ((1, GRAY, 0.8), (32, ORANGE, 1.1), (1024, PURPLE, 1.8)):
        ax[1].loglog(k[s], power[:m, s].mean(0), c=c, lw=lw, label=f"{m} line{'s' if m > 1 else ''}")
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set(xlabel=r"$k_\parallel$ [s/km]", ylabel=r"$P_{1D}$ [km/s]", title="Averaging lines beats down the noise")
    ax[1].legend(loc="lower left")
    save(fig, "tune_and_average")
    print("A %.3f" % amp)


def cube_slices(jeans):
    box = gaussian_box(jeans, 40.0, 128, seed=7, exact_amplitude=True)
    f = growth_rate(Z, OM, H)
    real = fgpa_flux_box(box, 40.0, 1.5, 0.696)
    full = fgpa_flux_box(box, 40.0, 1.5, 0.696, f=f, thermal_sigma_mpch=10 / V)
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.75), sharey=True)
    kw = dict(origin="lower", extent=(0, 40, 0, 40), rasterized=True, interpolation="nearest")
    a = ax[0].imshow(np.log10(lognormal_density(box["delta"]))[40], cmap="magma", vmin=-1.2, vmax=1, **kw)
    b = ax[1].imshow(real["flux"][40], cmap="viridis", vmin=0, vmax=1, **kw)
    c = ax[2].imshow(full["flux"][40], cmap="viridis", vmin=0, vmax=1, **kw)
    for m, x, t in zip((a, b, c), ax, (r"$\log_{10}\Delta$", "$F$, no velocities", "$F$, with velocities")):
        fig.colorbar(m, ax=x, orientation="horizontal", pad=0.2, fraction=0.05)
        x.set_title(t)
        x.set_xlabel("along sightline [Mpc/$h$]", fontsize=8)
        x.axhline(21.9, c="w", lw=0.8, ls="--")
    ax[0].set_ylabel("across [Mpc/$h$]")
    save(fig, "cube_slices")


def angles():
    seeds = range(1, 7)
    on = [run_cube(seed=s) for s in seeds]
    off = [run_cube(seed=s, apply_rsd=False) for s in seeds]
    key = "p3d_flux"
    k = on[0]["k_cent"]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    for a, runs, t in ((ax[0], off, "Velocities off"), (ax[1], on, "Velocities on")):
        p = np.mean([r[key] for r in runs], axis=0)
        for i, (c, l) in enumerate(zip((GRAY, GREEN, PURPLE, ORANGE), (r"$\mu<0.25$ (across)", "0.25-0.5", "0.5-0.75", r"$\mu>0.75$ (along)"))):
            a.semilogx(k, p[i] / np.nanmean(p, axis=0), c=c, marker="o", ms=3, lw=1.3, label=l)
        a.set(title=t, xlabel=r"$k$ [$h$/Mpc]", ylim=(0, 2.2))
        a.axhline(1, c=GRAY, lw=0.5)
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_ylabel(r"$P_F(k,\mu)$ / mean over $\mu$")
    ax[1].legend(fontsize=7, loc="lower left", ncol=2)
    save(fig, "angles")
    p, q = (np.mean([r[key] for r in runs], axis=0) for runs in (on, off))
    print("k", k.round(2), "along/across on", (p[3] / p[0]).round(2), "off", (q[3] / q[0]).round(2))


def response():
    seeds = range(1, 7)
    hi = [run_cube(seed=s, As=1.1 * AS) for s in seeds]
    lo = [run_cube(seed=s) for s in seeds]
    k = lo[0]["k_skm"]
    s = (k > 0) & (k < 0.03)
    r = np.mean([a["p1d_kms"][s] for a in hi], 0) / np.mean([a["p1d_kms"][s] for a in lo], 0)
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.semilogx(k[s], 100 * (hi[0]["p1d_kaiser_kms"][s] / lo[0]["p1d_kaiser_kms"][s] - 1), c=PURPLE, lw=1.8, label="Path A: bias held fixed")
    ax.semilogx(k[s], 100 * (r - 1), c=ORANGE, lw=1.8, label="Path C: mean flux held fixed")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(xlabel=r"$k_\parallel$ [s/km]", ylabel=r"change in $P_{1D}$ [%]", ylim=(0, 12))
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.65))
    save(fig, "response")
    print("A: default %.4f, As+10%% %.4f; response %% min %.2f max %.2f" % (np.mean([a["A"] for a in lo]), np.mean([a["A"] for a in hi]), 100 * (r.min() - 1), 100 * (r.max() - 1)))


if __name__ == "__main__":
    raw, jeans = tables()
    saturation()
    what_power_means()
    matter_power(raw, jeans)
    projection_weight(jeans)
    one_line(jeans)
    cube_slices(jeans)
    angles()
    response()
