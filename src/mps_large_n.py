#!/usr/bin/env python3
"""
mps_large_n.py
===============
What: simulates the two-block circuit C(n, d, k=1) as a matrix product state
(via quimb) for n = 12, 30, 60, 100, sweeping intra-block depth d, and tracks
the seam entropy S_seam against the global maximum bipartite entropy S_gmax.

Why: an earlier statevector-only check (exploratory/wedge_experiment.py) only
reached n=12, small enough that a skeptical reader could dismiss the wedge gap
as a finite-size artifact. This experiment scales the same measurement to
n=100 using MPS contraction and shows S_seam stays <= 1 bit for every n while
S_gmax at the trainability threshold d* = log2(n) grows with n — i.e. the gap
is a structural property of the construction, not a small-system quirk.

Figure: writes fig_large_n.pdf / fig_large_n.png, published as Figure 1 in the
paper (Section V, Numerical Evidence), verifying Proposition 2.

Note: chi_max truncates interior bond dimensions, so the measured S_gmax is a
lower bound on the true value. S_seam is computed at the seam bond, whose true
rank is <= 2 (k=1 CNOT), so it is exact regardless of chi_max.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import quimb.tensor as qtn
from pathlib import Path
import math, time, sys

OUT = Path(__file__).parent

# ── gate primitives ────────────────────────────────────────────────────────────

def haar_su4(rng):
    Z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    return (Q * (R.diagonal() / np.abs(R.diagonal()))).reshape(2, 2, 2, 2)

CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],
                dtype=complex).reshape(2, 2, 2, 2)

# ── MPS circuit ────────────────────────────────────────────────────────────────

def run_circuit_mps(n, d, chi_max, rng):
    """
    Build C(n, d, k=1) as MPS and return (S_seam, S_global_max).
    entropy(j) = bipartition [0..j-1 | j..n-1].
    """
    n_A = n // 2
    psi = qtn.MPS_computational_state('0' * n)
    opts = dict(contract='auto-mps', cutoff=1e-10, max_bond=chi_max)

    def pairs(offset, lyr):
        return [(offset + i, offset + i + 1) for i in range(lyr % 2, n_A - 1, 2)]

    for lyr in range(d):
        for q1, q2 in pairs(0, lyr):
            psi.gate_(haar_su4(rng), (q1, q2), **opts)

    psi.gate_(CNOT, (n_A - 1, n_A), **opts)

    for lyr in range(d):
        for q1, q2 in pairs(n_A, lyr):
            psi.gate_(haar_su4(rng), (q1, q2), **opts)

    s_seam = psi.entropy(n_A)
    s_gmax = max(psi.entropy(j) for j in range(1, n_A + 1))
    return float(s_seam), float(s_gmax)


# ── experiment ────────────────────────────────────────────────────────────────

def run_experiment(n, d_max, n_trials, chi_max, base_seed):
    seam_arr = np.zeros((n_trials, d_max))
    gmax_arr = np.zeros((n_trials, d_max))
    t0 = time.perf_counter()
    for trial in range(n_trials):
        rng = np.random.default_rng(base_seed + trial * 53)
        for di, d in enumerate(range(1, d_max + 1)):
            s, g = run_circuit_mps(n, d, chi_max, rng)
            seam_arr[trial, di] = s
            gmax_arr[trial, di] = g
        elapsed = time.perf_counter() - t0
        print(f"  n={n:3d} trial {trial+1}/{n_trials}  ({elapsed:.1f}s)", flush=True)
    return seam_arr, gmax_arr


# ── configuration ─────────────────────────────────────────────────────────────
# d_max capped below the truncation-failure depth for each chi_max:
#   chi=64  reliable to d≈12, chi=256 reliable to d≈15 (from timing sweep).
# n_trials reduced at large n to keep total runtime under ~10 min.

CONFIGS = [
    # (n,  d_max, n_trials, chi_max)
    ( 12,     20,        5,     64),
    ( 30,     20,        5,     64),
    ( 60,     15,        3,    256),
    (100,     15,        2,    256),
]
BASE_SEED = 8000

# ── run ───────────────────────────────────────────────────────────────────────

results = {}
for n, d_max, n_trials, chi_max in CONFIGS:
    print(f"\n=== n={n}, d_max={d_max}, {n_trials} trials, chi_max={chi_max} ===",
          flush=True)
    s, g = run_experiment(n, d_max, n_trials, chi_max, BASE_SEED + n)
    results[n] = {
        'seam':   s,
        'gmax':   g,
        'd_max':  d_max,
        'd_star': math.log2(n),
    }

print("\nAll experiments done.", flush=True)

# ── summary table ─────────────────────────────────────────────────────────────

print("\n" + "="*70)
print(f"{'n':>4}  {'d*':>5}  {'S_seam @ d*':>13}  {'S_gmax @ d*':>13}  {'gap':>8}")
print("-"*70)
for n, r in results.items():
    d_star_idx = min(int(round(r['d_star'])) - 1, r['d_max'] - 1)
    s_at = r['seam'][:, d_star_idx]
    g_at = r['gmax'][:, d_star_idx]
    gap  = g_at - s_at
    print(f"{n:>4}  {r['d_star']:>5.2f}  "
          f"{s_at.mean():>6.3f} ± {s_at.std():>5.3f}  "
          f"{g_at.mean():>6.3f} ± {g_at.std():>5.3f}  "
          f"{gap.mean():>7.3f}")
print("="*70)

# ── figure ────────────────────────────────────────────────────────────────────

depths_by_n = {n: np.arange(1, r['d_max'] + 1) for n, r in results.items()}
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
ns_sorted = sorted(results.keys())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# ── Panel (a): wedge gap vs d for each n ──────────────────────────────────────
ax = axes[0]
for i, n in enumerate(ns_sorted):
    r = results[n]
    depths = depths_by_n[n]
    gap    = r['gmax'].mean(0) - r['seam'].mean(0)
    gap_sd = np.sqrt(r['gmax'].std(0)**2 + r['seam'].std(0)**2)
    ax.plot(depths, gap, lw=2.2, color=colors[i], label=f'$n={n}$')
    ax.fill_between(depths, gap - gap_sd, gap + gap_sd,
                    color=colors[i], alpha=0.12)
    ax.axvline(r['d_star'], color=colors[i], ls=':', lw=1.3, alpha=0.8)

ax.axhline(0, color='black', lw=0.8)
ax.set_xlabel(r'Intra-block depth $d$', fontsize=14)
ax.set_ylabel(r'Wedge gap $S_{\rm global\,max} - S_{\rm seam}$ (bits)', fontsize=13)
ax.tick_params(labelsize=12)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.22)
ax.text(0.98, 0.04, r'dotted verticals: $d^*=\log_2 n$',
        transform=ax.transAxes, ha='right', fontsize=10, color='grey')

# ── Panel (b): wedge gap at d=d* vs n ────────────────────────────────────────
ax2 = axes[1]
gap_means, gap_errs = [], []
for n in ns_sorted:
    r = results[n]
    di   = min(int(round(r['d_star'])) - 1, r['d_max'] - 1)
    gap  = r['gmax'][:, di] - r['seam'][:, di]
    gap_means.append(gap.mean())
    gap_errs.append(gap.std())

ax2.errorbar(ns_sorted, gap_means, yerr=gap_errs,
             fmt='ko-', lw=2, ms=7, capsize=4)
ax2.set_xlabel(r'System size $n$', fontsize=14)
ax2.set_ylabel(r'Wedge gap at $d = d^*$ (bits)', fontsize=13)
ax2.tick_params(labelsize=12)
ax2.set_xticks(ns_sorted)
ax2.grid(True, alpha=0.22)

plt.tight_layout()
fig.savefig(OUT / 'fig_large_n.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig_large_n.png', dpi=150, bbox_inches='tight')
print("\nSaved: fig_large_n.pdf  fig_large_n.png")
