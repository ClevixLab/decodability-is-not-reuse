# Decodability Is Not Reuse

**A Causal Diagnostic for Reuse and Construction in Compositional Emergence**

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> *Linear probes can show that a feature is decodable,*  
> *but not whether it is reusable for constructing a new capability.*

---

## One-sentence claim

**Feature decodability ≠ compositional reuse ≠ interaction construction.**  
We show these are distinct causal states, governed by different variables.

---

## When to cite this paper

This paper is most relevant when citing work on:

1. **Decodability ≠ causal reuse** — limitations of linear probes as evidence of compositional structure
2. **Compositional emergence** from pretrained primitive features
3. **Frozen-readout vs trainable-body** interventions in representation learning
4. **Low-compute causal diagnostics** for mechanistic interpretability
5. **Timing predictors** for grokking-like first-passage emergence
6. **Body plasticity** as a gate for nonlinear feature construction
7. **Transfer alignment and negative transfer** in pretrained representations

---

## Key results

| Finding | Result |
|---------|--------|
| AND/OR from frozen library | 100% grok rate (8 seeds) |
| XOR from frozen body | **0/32** — *p* < 10⁻²⁸ |
| XOR with trainable body + correct features | **32/32** — body plasticity confirmed |
| XOR: full-arch scratch (hidden=256, no library) | 0/32 — features necessary |
| XOR: irrelevant library | 0/32 — correct features necessary |
| Coverage < 0.9 | 0/144 composites grok |
| Timing predictor: coverage | R²≈0 (saturates at 1.0) |
| Timing predictor: signal energy *E*_P | ρ=−0.31, *p*=0.031, *n*=48 |

XOR construction requires **both** body plasticity **and** correct pretrained features.  
Neither alone is sufficient (*p* < 10⁻²⁸ for each failure cell).

---

## The Reuse–Construction Diagnostic (RCD)

A **reusable** low-compute causal protocol (5 steps):

| Step | Test | Latent variable |
|------|------|----------------|
| R1 | Primitive availability | *A*_P — probe correlation |
| R2 | Frozen readout test | *L*_C — can frozen head grok? |
| R3 | Trainable construction test | *B*_C — trainable–frozen gap |
| R4 | Causal perturbation | ablate-needed / ablate-other / random / scratch |
| R5 | Signal energy timing | *E*_P — Spearman with first-passage delay |

**Seven latent state variables:**

| Symbol | Name | Governs |
|--------|------|---------|
| *A*_P | Primitive availability | Whether primitive is decodable |
| *E*_P | Signal energy | How fast construction proceeds |
| *L*_C | Readout accessibility | Whether frozen head suffices |
| *I*_PQ | Interaction constructability | Whether P·Q feature is built |
| *B*_C | Body plasticity | Whether construction can occur |
| *R*_C | Reorganisation cost | Interference with future composites |
| *T*_C | Transfer alignment | Benefit vs. harm of pretraining |

---

## Reproduce

```bash
pip install -r requirements.txt

# Experiment 1: Frozen-body reuse (8 seeds, ~8h on RTX 4000 Ada)
python operator_reuse_v8.py --mode run --backend torch --seeds 8

# Experiment 2: Trainable-body causal (3 seeds, ~6h)
python operator_reuse_v8.py --mode causal --backend torch --seeds 3 \
  --resume <run_directory>

# Dose-response / coverage threshold (3 seeds, ~3h)
python operator_reuse_v8.py --mode doseresponse --backend torch --seeds 3 \
  --resume <run_directory>

# Reproduce all figures (from pre-computed CSVs)
python scripts/make_figures.py

# Reproduce all paper numbers
python scripts/analyze_results.py
```

**Expected outputs:**
```
results/
  run.csv              ← Experiment 1 (frozen reuse, 8 seeds)
  causal.csv           ← Experiment 2 (body plasticity, 3 seeds)
  doseresponse.csv     ← Coverage threshold analysis
figures/
  fig1_dissociation.png
  fig2_type12.png
  fig3_threshold_timing.png
  fig4_energy_sweep.png
  fig5_causal_summary.png
```

Pre-computed results and figures are in `data/` and `figures/`.

---

## How this relates to other work

| Paper | Their question | Our question |
|-------|---------------|-------------|
| Sous et al. 2026 | *How* does composition work (circuit)? | *When/whether* can composition happen (preconditions)? |
| Power et al. 2022 | When does grokking occur? | What predicts grokking **timing**? |
| Nanda et al. 2023 | What circuit enables grokking? | What representational state gates emergence? |
| Elhage et al. 2022 | How are features stored? | How does storage constrain construction? |
| Hewitt & Liang 2019 | Probing methodology | Probing ≠ causal reuse |

---

## Citation

```bibtex
@article{truong2026decodability,
  title     = {Decodability Is Not Reuse: A Causal Diagnostic for Reuse
               and Construction in Compositional Emergence},
  author    = {Truong, Xuan Khanh and Doan, Hoang Viet and Luu, Duc Trung},
  journal   = {arXiv preprint arXiv:XXXX.XXXXX},
  year      = {2026},
  url       = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

---

## Keywords

mechanistic interpretability · decodability · compositional emergence · linear probes ·
causal intervention · primitive availability · interaction constructability · body plasticity ·
signal energy · grokking · first-passage time · reuse-construction diagnostic · feature reuse

---

*[H&K Research Studio](https://hkresearch.studio) · [Clevix LLC](https://clevix.vn) — Hanoi, Vietnam*  
*Contact: khanh@clevix.vn*
