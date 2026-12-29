#!/usr/bin/env python3
"""Figures for docs/pipeline_guide.tex. Run from the repository root."""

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
from p1d.box3d import fgpa_flux_box, gaussian_box, growth_rate, los_displacement
from p1d.fgpa_field import SkewerConfig, lognormal_density, optical_depth_unit, run_fgpa_skewers
from p1d.flux import velocity_per_mpch
from p1d.jeans import with_jeans
from p1d.matter_table import TabulatedMatterPower

OUT = ROOT / "docs" / "guide_figures"
Z, OM, OB, H, NS, AS = 3.0, 0.31, 0.049, 0.67, 0.965, 2.1e-9
PURPLE, ORANGE, GREEN, GRAY = "#534AB7", "#C2491D", "#1D7A5C", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    print("wrote", name)


def waves():
    x = np.linspace(0, 1, 600)
    rng = np.random.default_rng(4)
    amps, ks = [1.0, 0.7, 0.45, 0.3], [1, 3, 6, 11]
    parts = [a * np.cos(2 * np.pi * (k * x + rng.uniform())) for a, k in zip(amps, ks)]
    delta = sum(parts)
    big = np.exp(delta - 0.5 * delta.var())
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.1), sharex=True)
    for i, p in enumerate(parts):
        ax[0].plot(x, p - 2.6 * i, c=PURPLE, lw=1.2)
    ax[1].plot(x, delta, c=PURPLE, lw=1.4)
    ax[1].axhline(-1, c=GRAY, lw=0.8, ls="--")
    ax[2].plot(x, big, c=ORANGE, lw=1.4)
    ax[2].axhline(1, c=GRAY, lw=0.8, ls="--")
    for a, t in zip(ax, ["1. Waves, random phases", r"2. Their sum, $\delta_G$", r"3. Density $\Delta>0$"]):
        a.set_title(t, fontsize=9)
        a.set_xticks([])
    ax[0].set_yticks([])
    save(fig, "waves")


def tables():
    t = TabulatedMatterPower.from_eisenstein_hu(Z, NS, AS, OM, OB, H, kmin=1e-3, kmax=120.0, n_k=4000)
    return t, with_jeans(t, 0.1)


def stages(table):
    length, n = 40.0, 128
    v = float(velocity_per_mpch(Z, OM, H))
    box = gaussian_box(table, length, n, seed=7, exact_amplitude=True)
    f = growth_rate(Z, OM, H)
    dens = lognormal_density(box["delta"])
    shift = los_displacement(box, f, length) * v
    res = fgpa_flux_box(box, length, 1.5, 0.696, f=f, thermal_sigma_mpch=10 / v)
    before = np.exp(-res["A"] * optical_depth_unit(dens, 1.5))
    i, j = 40, 70
    x = (np.arange(n) + 0.5) * length / n
    fig, ax = plt.subplots(4, 1, figsize=(6.4, 5.4), sharex=True)
    ax[0].plot(x, box["delta"][i, j], c=PURPLE, lw=1.2)
    ax[0].axhline(0, c=GRAY, lw=0.5)
    ax[0].set_ylabel(r"$\delta_G$")
    ax[1].semilogy(x, dens[i, j], c=PURPLE, lw=1.2)
    ax[1].axhline(1, c=GRAY, lw=0.5)
    ax[1].set_ylabel(r"$\Delta$")
    ax[2].plot(x, shift[i, j], c=PURPLE, lw=1.2)
    ax[2].axhline(0, c=GRAY, lw=0.5)
    ax[2].set_ylabel("shift [km/s]")
    ax[3].plot(x, before[i, j], c=GRAY, lw=1, ls="--", label="before shift and blur")
    ax[3].plot(x, res["flux"][i, j], c=ORANGE, lw=1.2, label="final")
    ax[3].set(ylabel="$F$", xlabel=r"position along the sightline [Mpc/$h$]", ylim=(-0.03, 1.35), xlim=(0, length))
    ax[3].legend(ncol=2, frameon=False, loc="upper right", fontsize=8)
    fig.align_ylabels()
    save(fig, "stages")


def compare(table):
    cube, real = run_cube(), run_cube(apply_rsd=False)
    lines = run_fgpa_skewers(table, SkewerConfig(length_mpch=40.0, n_pixels=1024, n_skewers=4000, target_mean_flux=0.696))
    fig, ax = plt.subplots(figsize=(4.7, 3.1))
    k = cube["k_skm"]
    s = (k > 0) & (k < 0.05)
    q = (lines["k_skm"] > 0) & (lines["k_skm"] < 0.05)
    ax.loglog(k[s], cube["p1d_kaiser_kms"][s], c=PURPLE, lw=1.6, label="Path A: Kaiser")
    ax.loglog(lines["k_skm"][q], lines["p1d_flux_kms"][q], c=GREEN, lw=1.6, label="Path B: 1D lines")
    ax.loglog(k[s], real["p1d_kms"][s], c=GRAY, lw=1.6, ls="--", label="Path C: cube, no velocities")
    ax.loglog(k[s], cube["p1d_kms"][s], c=ORANGE, lw=1.6, label="Path C: cube, full")
    ax.set(xlabel=r"$k_\parallel$ [s/km]", ylabel=r"$P_{1D}$ [km/s]")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=8)
    save(fig, "compare")
    for c in (0.005, 0.02):
        g = lambda kk, p: float(np.interp(c, kk, p))
        print(c, "kaiser %.2f lines %.2f cube-real %.2f cube %.2f" % (
            g(k, cube["p1d_kaiser_kms"]), g(lines["k_skm"], lines["p1d_flux_kms"]), g(k, real["p1d_kms"]), g(k, cube["p1d_kms"])))


def convergence(raw, jeans):
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ns = [512, 1024, 2048, 4096]
    for t, c, lab, mk in ((raw, ORANGE, "no Jeans", "o"), (jeans, PURPLE, r"$x_J=100$ kpc/$h$", "s")):
        y = []
        for n in ns:
            r = run_fgpa_skewers(t, SkewerConfig(n_pixels=n))
            s = (r["k_skm"] > 1.5e-3) & (r["k_skm"] < 0.01)
            y.append(r["p1d_flux_kms"][s].mean())
        print(lab, dict(zip(ns, np.round(y, 2))))
        ax[0].plot(ns, y, c=c, marker=mk, ms=4, label=lab)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(ns, [str(n) for n in ns])
    ax[0].set(ylim=(0, 32), xlabel=r"pixels per 200 Mpc/$h$ line", ylabel=r"mean $P_{1D}$ [km/s]")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    for rsd, ls in ((True, "-"), (False, "--")):
        p = {m: np.mean([run_cube(n_los=m, seed=s, apply_rsd=rsd)["p1d_kms"][1:64] for s in (1, 2, 3)], axis=0) for m in (128, 256, 512)}
        k = run_cube(n=8, n_los=128)["k_skm"][1:64]
        for m, c in ((128, ORANGE), (256, PURPLE)):
            ax[1].semilogx(k, p[m] / p[512], c=c, ls=ls, lw=1.4, label=f"{m} cells, velocities {'on' if rsd else 'off'}")
    ax[1].axhline(1, c=GRAY, lw=0.6)
    ax[1].set(ylim=(0.6, 2.0), xlabel=r"$k_\parallel$ [s/km]", ylabel=r"$P_{1D}$ / $P_{1D}$(512 cells)")
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, "convergence")


if __name__ == "__main__":
    raw, jeans = tables()
    waves()
    stages(jeans)
    compare(jeans)
    convergence(raw, jeans)
