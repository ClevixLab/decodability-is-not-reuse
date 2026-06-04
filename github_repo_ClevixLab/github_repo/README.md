# Decodability Is Not Reuse

**A Causal Diagnostic for Reuse and Construction in Compositional Emergence**

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> *Linear probes can show that a feature is decodable,  
> but not whether it is reusable for constructing a new capability.*

---

## One-sentence claim

**Feature decodability ≠ compositional reuse ≠ interaction construction.**  
We show these are distinct causal states, governed by different variables.

---

## Key results

| Finding | Result |
|---------|--------|
| AND/OR from frozen library | 100% grok rate (8 seeds) |
| XOR from frozen body | **0/32** — *p* < 10⁻¹⁵ |
| XOR with trainable body | **12/12** — body plasticity confirmed |
| Scratch-matched (no library) | 0/12 — library scaffold necessary |
| Coverage < 0.9 | 0/144 composites grok |
| Timing predictor: coverage | R²=0 (saturates at 1.0) |
| Timing predictor: signal energy *E*_P | ρ=−0.31, *p*=0.031 |

---

## The Reuse–Construction Diagnostic (RCD)

A five-step low-compute causal protocol:

| Step | Test | Variable |
|------|------|----------|
| R1 | Primitive availability | *A*_P — probe correlation |
| R2 | Frozen readout | *L*_C — can frozen head grok? |
| R3 | Trainable construction | *B*_C — trainable–frozen gap |
| R4 | Causal perturbation | ablate-needed / ablate-other / random / scratch |
| R5 | Signal energy timing | *E*_P — Spearman with delay |

**Seven latent state variables:**  
*A*_P (availability) · *E*_P (signal energy) · *L*_C (readout accessibility) ·  
*I*_PQ (interaction constructability) · *B*_C (body plasticity) ·  
*R*_C (reorganisation cost) · *T*_C (transfer alignment)

---

## Reproduce

```bash
pip install -r requirements.txt

# Experiment 1: Frozen-body reuse (8 seeds, ~8h)
python operator_reuse_v8.py --mode run --backend torch --seeds 8

# Experiment 2: Trainable-body causal (3 seeds, ~6h)
python operator_reuse_v8.py --mode causal --backend torch --seeds 3 \
  --resume <run_directory>

# Dose-response (3 seeds, ~3h)
python operator_reuse_v8.py --mode doseresponse --backend torch --seeds 3 \
  --resume <run_directory>
```

**Expected outputs:**

```
results/
  run.csv              ← Experiment 1 (frozen reuse)
  causal.csv           ← Experiment 2 (body plasticity)
  doseresponse.csv     ← Coverage threshold analysis
figures/
  fig1_dissociation.png
  fig2_type12.png
  fig3_threshold_timing.png
  fig4_energy_sweep.png
  fig5_causal_summary.png
```

---

## When to cite this paper

This paper is most relevant for:

1. **Decodability ≠ causal use** — citing limitations of linear probes
2. **Compositional emergence from primitive features**
3. **Frozen readout vs trainable construction** in representation learning
4. **Low-compute causal diagnostics** for mechanistic interpretability
5. **Timing predictors for grokking-like first-passage emergence**
6. **Transfer alignment and negative transfer** in pretrained representations

---

## How this relates to other work

| Paper | Their question | Our question |
|-------|---------------|-------------|
| Sous et al. 2026 | How does composition happen (circuit)? | When/whether can composition happen (preconditions)? |
| Power et al. 2022 | When does grokking occur? | What predicts grokking timing? |
| Nanda et al. 2023 | What circuit enables grokking? | What representational state gates emergence? |
| Elhage et al. 2022 | How are features stored? | How does storage constrain construction? |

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

*[H&K Research Studio](https://hkresearch.studio) · [Clevix LLC](https://clevix.vn) — Hanoi, Vietnam*
