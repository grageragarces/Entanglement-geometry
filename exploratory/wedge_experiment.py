#!/usr/bin/env python3
"""
wedge_experiment.py
=====================
What: builds a two-block circuit (n=12 qubits, n_A=n_B=6, k seam CNOTs
in {1,2}) via direct statevector simulation and sweeps intra-block depth
d = 1..20, tracking seam entropy against the global maximum bipartite entropy.

Circuit structure:
  [Block A brickwork, depth d]  --  [k seam CNOTs]  --  [Block B brickwork, depth d]

Why: this was the first numerical check that seam entropy stays flat while
global entanglement grows with depth d — the core claim behind Proposition 2's
wedge. Kept here as a record of that early check; it only reaches n=12, which
is not large enough to rule out a finite-size artifact, so it was superseded
by src/mps_large_n.py, which reruns the same measurement via MPS simulation
up to n=100 and is what the paper actually reports (Figure 1).

Figure: writes fig_wedge.pdf / fig_wedge.png. Not used in the final paper.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).parent   # output directory = this script's folder

# -----------------------------------------------------------------------
# Core primitives
# -----------------------------------------------------------------------

def haar_unitary(rng):
    """Haar-random SU(4) gate via QR of complex Gaussian matrix."""
    Z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    return Q * (R.diagonal() / np.abs(R.diagonal()))   # fix Haar measure


def apply_gate(state, gate, q1, q2, n):
    """Apply 4x4 unitary to qubits q1, q2 of an n-qubit statevector."""
    perm     = [q1, q2] + [i for i in range(n) if i != q1 and i != q2]
    inv_perm = np.argsort(perm)
    s = np.transpose(state.reshape([2] * n), perm)
    s = (gate @ s.reshape(4, -1)).reshape(s.shape)
    return np.transpose(s, inv_perm).reshape(-1)


def ent_entropy(state, n, j):
    """Von Neumann entanglement entropy (bits) at bipartition j | n-j."""
    sv = np.linalg.svd(state.reshape(2**j, 2**(n - j)), compute_uv=False)
    p  = sv**2
    p  = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)


def brickwork_pairs(offset, n_block, layer):
    """Nearest-neighbour gate pairs for one brickwork layer (alternating)."""
    start = layer % 2   # 0 → even layer: (0,1),(2,3),...; 1 → odd: (1,2),(3,4),...
    return [(offset + i, offset + i + 1) for i in range(start, n_block - 1, 2)]


# -----------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------

def run_experiment(n, n_A, d_max, k_seam, n_trials, base_seed):
    """
    For each trial and depth d:
      1. Build |0...0>.
      2. Apply block-A brickwork (depth d, random SU(4)).
      3. Apply k_seam CNOT(s) at the seam.
      4. Apply block-B brickwork (depth d, random SU(4)).
      5. Compute S_seam and S_global_max.

    Returns seam_arr, gmax_arr  each of shape (n_trials, d_max).
    """
    seam_arr = np.zeros((n_trials, d_max))
    gmax_arr = np.zeros((n_trials, d_max))

    for trial in range(n_trials):
        rng = np.random.default_rng(base_seed + trial)
        for di, d in enumerate(range(1, d_max + 1)):

            state = np.zeros(2**n, dtype=complex); state[0] = 1.0

            # --- Block A ---
            for lyr in range(d):
                for (q1, q2) in brickwork_pairs(0, n_A, lyr):
                    state = apply_gate(state, haar_unitary(rng), q1, q2, n)

            # --- Seam ---
            state = apply_gate(state, CNOT, n_A - 1, n_A, n)         # CNOT on (5,6)
            if k_seam == 2:
                state = apply_gate(state, CNOT, n_A - 2, n_A + 1, n) # CNOT on (4,7)

            # --- Block B ---
            for lyr in range(d):
                for (q1, q2) in brickwork_pairs(n_A, n_A, lyr):
                    state = apply_gate(state, haar_unitary(rng), q1, q2, n)

            # --- Entanglement ---
            seam_arr[trial, di] = ent_entropy(state, n, n_A)          # j = 6
            gmax_arr[trial, di] = max(                                 # j = 1..6
                ent_entropy(state, n, j) for j in range(1, n_A + 1)
            )

    return seam_arr, gmax_arr


# -----------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------

N      = 12
N_A    = 6
D_MAX  = 20
N_T    = 10     # trials per (d, k) — enough for mean ± std bands
SEED   = 42

print("Running k=1 experiment  (10 trials × 20 depths) ...", flush=True)
s1, g1 = run_experiment(N, N_A, D_MAX, k_seam=1, n_trials=N_T, base_seed=SEED)
print("Running k=2 experiment ...", flush=True)
s2, g2 = run_experiment(N, N_A, D_MAX, k_seam=2, n_trials=N_T, base_seed=SEED + 200)
print("Done.", flush=True)

depths = np.arange(1, D_MAX + 1)

# Summary stats
for tag, s, g in [("k=1", s1, g1), ("k=2", s2, g2)]:
    print(f"\n=== {tag} ===")
    for di, d in [(0,1),(4,5),(9,10),(14,15),(19,20)]:
        print(f"  d={d:2d}: S_seam={s[:,di].mean():.3f}±{s[:,di].std():.3f}"
              f"   S_gmax={g[:,di].mean():.3f}±{g[:,di].std():.3f}")


# -----------------------------------------------------------------------
# Figure
# -----------------------------------------------------------------------

import math

# Trainability threshold: d* = log₂(n) — below this depth, 1D brickwork is
# barren-plateau-free; above it, entanglement growth causes gradient concentration.
D_STAR = math.log2(N)   # ≈ 3.58 for n=12


fig, ax = plt.subplots(figsize=(6.0, 4.2))

sm = s1.mean(0); ss = s1.std(0)
gm = g1.mean(0); gs = g1.std(0)

# The wedge is the gap: S_global_max - S_seam
gap    = gm - sm
gap_sd = np.sqrt(gs**2 + ss**2)   # combined std (independent samples)

# Zero baseline
ax.axhline(0, color="black", lw=0.8)

# Trainability threshold
ax.axvline(D_STAR, color="darkorange", ls="--", lw=1.8,
           label=fr"Trainability threshold $d^*=\log_2 n\approx{D_STAR:.1f}$")
ax.text(D_STAR - 0.2, 1.35, r"$\leftarrow$ trainable",
        ha="right", va="top", fontsize=8.5, color="darkorange")
ax.text(D_STAR + 0.2, 1.35, r"barren plateaus $\rightarrow$",
        ha="left", va="top", fontsize=8.5, color="darkorange")

# Green fill: trainable region under the gap — interpolate to reach exactly D_STAR
x_train = np.linspace(depths[0], D_STAR, 300)
gap_train = np.interp(x_train, depths, gap)
ax.fill_between(x_train, 0, gap_train, alpha=0.4, color="#2ca02c", zorder=0,
                label=r"Trainable region ($d < d^*$)")

# Gap curve in blue
ax.plot(depths, gap, color="#1f77b4", lw=2.4,
        label=r"Wedge gap  $S_{\rm global\,max} - S_{\rm seam}$")
ax.fill_between(depths, gap - gap_sd, gap + gap_sd, color="#1f77b4", alpha=0.15)

ax.set_xlabel(r"Intra-block depth $d$", fontsize=12)
ax.set_ylabel(r"Wedge gap $S_{\rm global\,max} - S_{\rm seam}$ (bits)", fontsize=11)
ax.set_xlim(0.5, D_MAX + 0.5)
ax.set_ylim(0, 1.55)
ax.grid(True, alpha=0.22)
ax.legend(fontsize=9, loc="upper left", framealpha=0.92)

plt.tight_layout()
fig.savefig(OUT / "fig_wedge.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_wedge.png", dpi=160, bbox_inches="tight")
print("\nSaved: fig_wedge.pdf  fig_wedge.png")
