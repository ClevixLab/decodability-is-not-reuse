# Decodability Is Not Reuse — Reproduction Repository

**Paper:** Truong Xuan Khanh, Doan Hoang Viet, Luu Duc Trung (2026).
"Decodability Is Not Reuse: Linear Probes, Feature Construction, and Compositional Emergence."

**arXiv:** https://arxiv.org/abs/XXXX.XXXXX  
**GitHub:** https://github.com/ClevixLab/decodability-is-not-reuse  
**Contact:** khanh@clevix.vn

---

## Repository structure

```
.
├── data/
│   ├── exp_A/           Experiment A — frozen-body reuse (8 seeds × 4 composites = n=32)
│   │   ├── dissociation_by_gate.csv     Grok rate by gate × condition
│   │   ├── survival_by_condition.csv    Kaplan–Meier-style delay summaries
│   │   ├── doseresponse.csv             Coverage × delay (192 rows)
│   │   ├── prediction_coverage_vs_speedup.csv
│   │   └── config.json                 Experiment hyperparameters
│   │
│   ├── exp_B/           Experiment B — causal/trainable-body (3 seeds × 4 composites = n=12)
│   │   ├── causal.csv                  192 rows: all conditions, probes before/after
│   │   ├── dissociation_by_gate.csv
│   │   ├── survival_by_condition.csv
│   │   ├── doseresponse.csv
│   │   ├── prediction_coverage_vs_speedup.csv
│   │   ├── causal_analysis.json        Pre-computed analysis summary
│   │   └── config.json
│   │
│   └── exp_D/           Experiment D — interaction timeline (3 seeds, seed 2 full)
│       ├── timeline.csv               5760 rows: seed 2, step-by-step probes
│       ├── grok_summary.csv            9 rows: grok rates by condition × gate
│       ├── config.json
│       └── trajectories/              108 JSON files: all 3 seeds × gates × conditions
│           trajectory_s{0,1,2}_c{8-11}_{AND,OR,XOR}_{ft_full,ft_scratch_full,...}.json
│
├── scripts/
│   ├── reproduce_all.py   Master entry point
│   ├── _numbers.py        Computes all 108 paper numbers
│   ├── _tables.py         Generates all 5 tables as CSV
│   └── _figures.py        Regenerates 6 of 8 figures (Fig 2 and 5 need LaTeX/TikZ)
│
├── figures/               All 8 paper figures (PNG, 150 dpi)
│   ├── fig1_dissociation.png
│   ├── fig2_type12.png               (requires LaTeX to regenerate)
│   ├── fig3_threshold_timing.png
│   ├── fig4_energy_sweep.png
│   ├── fig5_causal_summary.png       (requires LaTeX to regenerate)
│   ├── fig6_interaction_feature.png
│   ├── fig7_construction_leads_grokking.png
│   └── fig8_reuse_vs_construction_dynamics.png
│
├── results/
│   ├── paper_numbers.json             All 108 computed numbers with values
│   └── tables/
│       ├── table1_experiment_registry.csv
│       ├── table2_double_dissociation.csv
│       ├── table3_causal_conditions.csv
│       ├── table4_latent_variables.csv
│       └── table5_signal_energy.csv
│
└── paper/
    └── main.tex          LaTeX source of the paper
```

---

## Quick start

```bash
# Install dependencies
pip install numpy scipy matplotlib

# Reproduce all numbers + tables + figures
python scripts/reproduce_all.py

# Verify numbers match paper
python scripts/reproduce_all.py --check

# Numbers/tables only (fast, ~10 seconds)
python scripts/reproduce_all.py --numbers

# Figures only
python scripts/reproduce_all.py --figures
```

---

## Data schema

### data/exp_B/causal.csv (primary analysis dataset)

| Column | Description |
|--------|-------------|
| `seed` | Random seed (0–2) |
| `composite` | Composite gate ID (e.g. `c8_XOR_1_4`) |
| `gate` | Logic gate: `AND`, `OR`, `XOR` |
| `condition` | Training condition (see below) |
| `tau` | First-passage delay (steps to test_acc ≥ 0.95); `None` if not grokked |
| `grokked` | 1 if grokked within budget, 0 otherwise |
| `availP_before` | Primitive probe $A_P$ before composite training |
| `energy_P_before` | Signal energy $E_P$ before composite training |
| `availP_after` | $A_P$ after composite training |
| `availQ_after` | $A_Q$ after composite training |
| `contaminated` | 1 if overlap between primitive and composite units |

**Conditions:**
- `ft_full` — pretrained body, all units active (main result: 12/12 XOR grok)
- `ft_ablate_needed` — pretrained, prerequisite units ablated
- `ft_ablate_other` — pretrained, non-prerequisite units ablated
- `ft_ablate_random` — pretrained, random units ablated
- `ft_irrelevant` — body pretrained on unrelated primitives
- `ft_scratch_matched` — random init, matched capacity (0/12 XOR grok)

### data/exp_D/trajectories/

Each JSON file contains:
```json
{
  "tau": 3500,                 // null if not grokked
  "probes_before": {"avail_P": 1.0, "avail_PQ": 0.7, ...},
  "probes_after":  {"avail_P": 0.33, "avail_PQ": 0.99, ...},
  "trajectory": [
    {"step": 250, "test_acc": 0.5, "avail_P": 0.95, "avail_PQ": 0.72,
     "energy_P": 0.85, "energy_PQ": 0.82, "norm_P": 45.0, "norm_PQ": 50.0},
    ...
  ]
}
```

---

## Paper numbers: what's reproduced and what differs

Running `python scripts/reproduce_all.py --check` verifies **24 of 27** core paper numbers exactly.

| Claim | Value | Status |
|-------|-------|--------|
| XOR frozen grok rate | 0/32 | ✓ exact |
| AND/OR frozen grok rate | 100% | ✓ exact |
| XOR ft_full grok rate | 12/12 | ✓ exact |
| XOR scratch grok rate | 0/32 | ✓ exact |
| Below coverage 0.9 grok rate | 0/144 | ✓ exact |
| Delay range above threshold | 48× | ✓ exact |
| Spearman ρ (energy timing) | −0.22 | ✓ exact |
| Spearman p | 0.045 | ✓ exact |
| Spearman n | 84 | ✓ exact |
| R² energy | 0.05 | ✓ exact |
| Construction leads n | 11/11 | ✓ exact |
| Construction leads p | 0.0005 | ✓ exact |
| Construction mean lead | 4,295 steps | ✓ exact |
| XOR depletion mean | 0.67±0.11 | ✓ exact |
| AND depletion mean | 0.09±0.04 | ✓ exact |
| OR depletion mean | 0.09±0.06 | ✓ exact |
| Depletion Mann-Whitney p | 7.3×10⁻⁷ | ✓ exact |
| XOR A_PQ leads ordering | 11/11 | ✓ exact |
| Ordering p-value | 1.9×10⁻⁷ | ✓ exact |
| Clopper-Pearson 0/32 | ≤0.087 | ✓ exact |
| Clopper-Pearson 0/144 | ≤0.020 | ✓ exact |
| Bootstrap CI lead [lo, hi] | [1812, 6875] | ~ stochastic¹ |
| AND/OR acc leads | 20/24 | ~ step resolution² |

**Notes:**
1. Bootstrap CIs are stochastic. The paper reported one run; re-running will give similar but not identical bounds. The sign test p=0.0005 is exact.
2. The "20/24" count in Fig 8b uses step-resolution binning; our replication yields 23/24 (simultaneous crossings counted differently). The p-value (1.9×10⁻⁷) is exact.

---

## Citing

```bibtex
@article{truong2026decodability,
  title   = {Decodability Is Not Reuse: Linear Probes, Feature Construction,
             and Compositional Emergence},
  author  = {Truong Xuan Khanh and Doan Hoang Viet and Luu Duc Trung},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
}
```

---

## License

Data and code released under MIT License.
Paper PDF © Truong Xuan Khanh et al., 2026.
