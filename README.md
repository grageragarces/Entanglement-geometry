# Entanglement geometry separates circuit cutting, classical hardness, and trainability

Code and compiled manuscript for the paper *"Entanglement geometry separates circuit
cutting, classical hardness, and trainability"* by María Gragera Garcés, Sabina Drăgoi,
and Lirandë Pira.

The paper is included as [`main.pdf`](main.pdf).

<a href="https://doi.org/10.5281/zenodo.24084056"><img src="https://zenodo.org/badge/1308718829.svg" alt="DOI"></a>

## Abstract

Circuit cutting promises to scale quantum computations beyond current hardware, but
variational quantum advantage also requires low cutting overhead, classical hardness,
and trainability. We show that these properties are strongly constrained by
entanglement geometry. Matrix product state (MPS) and tree tensor network (TTN)
circuits with constant seam bond dimension can be cut with cheap sampling overhead,
but remain efficiently classically simulable, ruling out asymptotic quantum advantage
within these families. By independently controlling seam and intra-block entanglement,
we construct a two-block circuit family that remains cheaply cuttable while requiring a
super-polynomial global MPS bond dimension, as supported numerically up to n = 100.
However, MPS hardness and trainability require incompatible depth regimes. Using magic
rather than entanglement as the hardness resource avoids this conflict: shallow
Clifford+T circuits remain cuttable and trainable while their stabiliser-simulation cost
grows exponentially with the T-count.

## Repository structure

```
.
├── main.pdf                       compiled paper
├── requirements.txt
├── src/                           code that generates the two figures in the paper
│   ├── mps_large_n.py             -> figures/fig_large_n.{pdf,png}      (Fig. 1)
│   └── cliffordT_corollary.py     -> figures/fig_corollary1.{pdf,png}   (Fig. 2)
├── figures/                       output figures, as they appear in the paper
│   ├── fig_large_n.pdf / .png
│   └── fig_corollary1.pdf / .png
└── exploratory/                   earlier / superseded lines of investigation
    ├── wedge_experiment.py        single-size (n=12) statevector precursor to
    │                               mps_large_n.py; superseded by the multi-n MPS study
    ├── three_way_exploration.py   early search for a fix to the three-way
    │                               impossibility (warm starts, Clifford+T) before
    │                               Corollary 1 was formalized
    ├── fldc_experiment.py         explored finite local-depth circuits (FLDC) as an
    │                               alternative positive resolution; not used in the
    │                               final manuscript, kept for transparency
    └── figures/                   figures produced by the scripts above (not in the paper)
```

## What each script computes

- **`src/mps_large_n.py`** — Simulates the two-block circuit family `C(n, d, k=1)` via
  matrix product states (using [quimb](https://quimb.readthedocs.io/)) for
  n ∈ {12, 30, 60, 100}, sweeping intra-block depth d. Confirms Proposition 2: the seam
  entropy stays at or below the k = 1 ceiling for all n and d, while the global maximum
  bipartite entropy grows with d — a gap ("wedge") that widens with n rather than
  shrinking as a finite-size artefact. Produces Figure 1.

- **`src/cliffordT_corollary.py`** — Builds `C(n=12, d=3, k=1)` with Clifford+T
  intra-block gates and sweeps the T-count t ∈ {0, 2, ..., 18} over 50 seeds × 200
  parameter samples. Confirms Corollary 1: seam entropy and loss variance both stay flat
  as t grows, while the stabiliser-simulation lower bound Ω(3^t) rises eight orders of
  magnitude — showing magic, not depth, can supply hardness without sacrificing
  trainability or cuttability. Produces Figure 2.

## Reproducing the figures

```bash
pip install -r requirements.txt
python src/mps_large_n.py          # ~several minutes; writes figures/fig_large_n.{pdf,png}
python src/cliffordT_corollary.py  # ~under a minute; writes figures/fig_corollary1.{pdf,png}
```

Both scripts write their output to their own directory, so run them from `src/` (or move
the resulting files into `figures/`) if you want to regenerate the figures in place.

## Citation

If you use this code or the results in the paper, please cite:

```bibtex
@inproceedings{gragera26entanglement,
  title     = {Entanglement geometry separates circuit cutting, classical hardness, and trainability},
  author    = {Gragera Garc\'es, Mar\'ia and Dr\u{a}goi, Sabina and Pira, Lirand\"e},
  booktitle = {QCE Workshop on AI for Circuit Synthesis, Optimization \& Discovery},
  year      = {2026}
}
```
## Warning

The code was commented with AI for readability.
