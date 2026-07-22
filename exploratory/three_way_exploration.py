#!/usr/bin/env python3
"""
three_way_exploration.py
==========================
What: tests two candidate ways to escape Proposition 3's three-way
impossibility (cheap cutting + classical hardness + trainability can't all
hold at once for fixed-depth brickwork circuits):

ROUTE 1 — Warm starts (near-identity init).
  Checks whether Var[<Z_5>] (a loss-variance proxy for gradient variance)
  survives at deep d for near-identity circuit initialisation, even though it
  collapses under random initialisation.

ROUTE 2 — Clifford+T (magic hardness, shallow depth).
  Keeps d = O(log n) so trainability holds, and adds Rz(pi/4) T-type gates to
  grow magic without growing entanglement depth. Checks that S_seam stays
  flat and loss variance stays non-zero as T-count grows.

Circuit: Ry(theta) on every qubit + CNOT brickwork, repeated d times,
         then seam CNOT, then same structure for block B.
Loss proxy: Var_{theta}[<Z_{n_A-1}>]  (variance of local Z on seam qubit).

Why: this was the informal search that led to the paper's actual result.
Route 1 (warm starts) was not pursued further — it dodges random-initialisation
barren plateaus but doesn't give a clean asymptotic argument. Route 2
(Clifford+T) is the one that worked, and was later formalized into Corollary 1
and verified rigorously by src/cliffordT_corollary.py.

Figure: writes fig_threeway.pdf / fig_threeway.png. Not used in the final
paper — superseded by fig_corollary1 (Figure 2), which reports the same
Clifford+T result with a cleaner experimental design.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).parent
N, N_A = 12, 6
CNOT4 = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
T_GATE = np.array([[1,0],[0,np.exp(1j*np.pi/4)]], dtype=complex)  # T = Rz(pi/4)


def ry2(theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def apply1(state, g, q, n):
    """Apply 2x2 gate g to qubit q of n-qubit statevector."""
    s = np.tensordot(g, state.reshape([2]*n), axes=([1], [q]))
    # tensordot leaves new axis at position 0; move it to position q
    perm = list(range(1, q+1)) + [0] + list(range(q+1, n))
    return np.transpose(s, perm).reshape(-1)


def apply2(state, g4, q1, q2, n):
    """Apply 4x4 gate g4 to qubits (q1, q2)."""
    perm     = [q1, q2] + [i for i in range(n) if i != q1 and i != q2]
    inv_perm = np.argsort(perm)
    s = np.transpose(state.reshape([2]*n), perm)
    s = (g4 @ s.reshape(4, -1)).reshape(s.shape)
    return np.transpose(s, inv_perm).reshape(-1)


def bw_pairs(offset, nb, layer):
    return [(offset+i, offset+i+1) for i in range(layer % 2, nb-1, 2)]


def run_circuit(n, n_A, d, thetas_A, thetas_B,
                t_qubits=None, t_angle=np.pi/4):
    """
    Block A: [Ry(theta) on each qubit] -> [CNOT brickwork], repeat d times.
    Seam:    CNOT(n_A-1, n_A).
    Block B: same structure.
    t_qubits: list of (qubit, layer) pairs where a T-type Rz(t_angle) is
              injected BEFORE the layer's Ry gates (for Route 2).
    thetas_A / thetas_B: (n_block, d) float arrays.
    """
    state = np.zeros(2**n, dtype=complex); state[0] = 1.0

    # Block A
    for lyr in range(d):
        # Optional T-gate injection
        if t_qubits:
            for (tq, tl) in t_qubits:
                if tl == lyr and tq < n_A:
                    state = apply1(state, T_GATE, tq, n)
        # Ry rotation layer
        for q in range(n_A):
            state = apply1(state, ry2(thetas_A[q, lyr]), q, n)
        # CNOT entangling layer
        for (q1, q2) in bw_pairs(0, n_A, lyr):
            state = apply2(state, CNOT4, q1, q2, n)

    # Seam CNOT
    state = apply2(state, CNOT4, n_A-1, n_A, n)

    # Block B
    for lyr in range(d):
        if t_qubits:
            for (tq, tl) in t_qubits:
                if tl == lyr and tq >= n_A:
                    state = apply1(state, T_GATE, tq, n)
        for q in range(n_A, n):
            state = apply1(state, ry2(thetas_B[q-n_A, lyr]), q, n)
        for (q1, q2) in bw_pairs(n_A, n_A, lyr):
            state = apply2(state, CNOT4, q1, q2, n)

    return state


def z_expectation(state, q, n):
    """<Z_q> for qubit q (0-indexed, big-endian)."""
    bit_pos = n - 1 - q
    bits = np.arange(2**n)
    sign = 1 - 2*((bits >> bit_pos) & 1)
    return float(np.real(np.dot(np.abs(state)**2, sign)))


def ent_entropy(state, n, j):
    sv = np.linalg.svd(state.reshape(2**j, 2**(n-j)), compute_uv=False)
    p  = sv**2; p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


# ── experiments ──────────────────────────────────────────────────────────

def loss_variance(d, n_trials, init_scale, t_qubits=None, seed_base=42):
    """
    Var_{theta}[<Z_{n_A-1}>] over random initialisations.
    Large variance = trainable landscape.
    Near-zero = barren plateau (loss concentrates, gradient vanishes).
    """
    vals = []
    for trial in range(n_trials):
        rng = np.random.default_rng(seed_base + trial)
        tA  = rng.uniform(-init_scale, init_scale, (N_A, d))
        tB  = rng.uniform(-init_scale, init_scale, (N_A, d))
        state = run_circuit(N, N_A, d, tA, tB, t_qubits)
        vals.append(z_expectation(state, N_A-1, N))
    return float(np.var(vals))


def seam_ent_mean(d, n_trials, init_scale, t_qubits=None, seed_base=42):
    vals = []
    for trial in range(n_trials):
        rng = np.random.default_rng(seed_base + trial)
        tA  = rng.uniform(-init_scale, init_scale, (N_A, d))
        tB  = rng.uniform(-init_scale, init_scale, (N_A, d))
        state = run_circuit(N, N_A, d, tA, tB, t_qubits)
        vals.append(ent_entropy(state, N, N_A))
    return float(np.mean(vals)), float(np.std(vals))


N_TRIALS = 80
LOG_N    = np.log2(N)
DEPTHS   = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]

print(f"n={N},  log_2(n) = {LOG_N:.2f}  (theoretical d* threshold)")
print(f"Trainable regime:  d = O(log n)  ↔  d ≤ ~{int(LOG_N)+1}")
print(f"Hard regime (Prop 2): d = ω(log n)  ↔  d >> {int(LOG_N)+1}\n")

# ── Route 1a: random init ────────────────────────────────────────────────
print("=== Route 1a  Var[<Z_5>] vs depth — random init (scale=π) ===")
lvar_rand = []
for d in DEPTHS:
    v = loss_variance(d, N_TRIALS, np.pi)
    lvar_rand.append(v)
    print(f"  d={d:2d}: {v:.5f}")

# ── Route 1b: near-identity init ─────────────────────────────────────────
print("\n=== Route 1b  Var[<Z_5>] vs depth — near-identity (scale=0.25) ===")
lvar_nearid = []
for d in DEPTHS:
    v = loss_variance(d, N_TRIALS, 0.25)
    lvar_nearid.append(v)
    print(f"  d={d:2d}: {v:.5f}")

# ── Route 2: shallow (d=3) + growing T-count ─────────────────────────────
D_SHALLOW = 3
T_COUNTS  = [0, 2, 4, 6, 9, 12, 18]
print(f"\n=== Route 2  Shallow d={D_SHALLOW}, growing T-count, random init ===")
lvar_T, S_seam_T = [], []
for nt in T_COUNTS:
    t_locs = [(q, lyr) for lyr in range(D_SHALLOW)
              for q in range(0, N_A, 2)][:nt]
    v = loss_variance(D_SHALLOW, N_TRIALS, np.pi, t_qubits=t_locs)
    sm, ss = seam_ent_mean(D_SHALLOW, N_TRIALS, np.pi, t_qubits=t_locs)
    lvar_T.append(v); S_seam_T.append((sm, ss))
    print(f"  T-count={nt:2d}: Var[loss]={v:.5f}  S_seam={sm:.3f}±{ss:.3f}")

# ── figure ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

ax = axes[0]
ax.axvline(LOG_N, color="grey", ls=":", lw=1.3,
           label=fr"$d^*=\log_2 n \approx {LOG_N:.1f}$")
ax.semilogy(DEPTHS, [max(v,1e-9) for v in lvar_rand],
            "r-o", lw=2, ms=5, label="Random init")
ax.semilogy(DEPTHS, [max(v,1e-9) for v in lvar_nearid],
            "b--s", lw=2, ms=5, label="Near-identity init ($\\varepsilon$=0.25)")
ax.set_xlabel(r"Intra-block depth $d$", fontsize=11)
ax.set_ylabel(r"$\mathrm{Var}[\langle Z_{n_A-1}\rangle]$  (loss variance proxy)",
              fontsize=10)
ax.set_title("(a) Gradient signal vs depth", fontsize=10)
ax.legend(fontsize=9); ax.grid(True, alpha=0.25)

ax = axes[1]; ax2 = ax.twinx()
ax.plot(T_COUNTS, lvar_T,  "g-o",  lw=2, ms=5,
        label="Loss variance (d=3)")
ax2.plot(T_COUNTS, [s[0] for s in S_seam_T], "b--s", lw=2, ms=5,
         label=r"$S_{\rm seam}$")
ax2.set_ylim(0, 2.5)
ax.set_xlabel("T-type gate count (Rz($\\pi/4$) injections)", fontsize=11)
ax.set_ylabel("Loss variance", fontsize=11, color="g")
ax2.set_ylabel("Seam entropy (bits)", fontsize=11, color="b")
ax.set_title(r"(b) Shallow Clifford$+T$: magic grows, signal survives",
             fontsize=10)
l1,b1 = ax.get_legend_handles_labels()
l2,b2 = ax2.get_legend_handles_labels()
ax.legend(l1+l2, b1+b2, fontsize=9, loc="upper right")
ax.grid(True, alpha=0.25)

fig.suptitle(
    r"Escaping Proposition 3 — $n=12$, $n_A=n_B=6$, $k=1$ seam CNOT, "
    r"80 seeds",
    fontsize=9, y=1.01)
plt.tight_layout()
fig.savefig(OUT/"fig_threeway.pdf", bbox_inches="tight")
fig.savefig(OUT/"fig_threeway.png", dpi=150, bbox_inches="tight")
print("\nSaved fig_threeway.pdf / .png")

# ── summary ───────────────────────────────────────────────────────────────
peak_d = DEPTHS[np.argmax(lvar_rand)]
print(f"\n── Summary ──")
print(f"  Random init: peak loss var = {max(lvar_rand):.5f} at d={peak_d}")
print(f"  Random init d=20:  {lvar_rand[-1]:.6f}")
print(f"  Near-id   d=20:    {lvar_nearid[-1]:.6f}")
ratio = lvar_nearid[-1] / (lvar_rand[-1]+1e-12)
print(f"  Ratio near-id/random at d=20: {ratio:.1f}x")
print(f"  Route 2: loss var range {min(lvar_T):.5f} – {max(lvar_T):.5f}  "
      f"(stable = good)")
print(f"  Route 2: S_seam range  {min(s[0] for s in S_seam_T):.3f} – "
      f"{max(s[0] for s in S_seam_T):.3f}  (flat = good)")
