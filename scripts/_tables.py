#!/usr/bin/env python3
"""
_tables.py — Generate all tables from the paper as CSV files.

Tables produced:
  table1_experiment_registry.csv
  table2_double_dissociation.csv
  table3_causal_conditions.csv
  table4_latent_variables.csv
  table5_signal_energy.csv
"""

import csv, json
import numpy as np
from pathlib import Path
from collections import defaultdict


def _load(path):
    return list(csv.DictReader(open(path)))


def write_table(path, rows, fieldnames=None):
    if not rows: return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  → {path.name}")


# ─── Table 1: Experiment Registry ─────────────────────────────────────────
def table_registry(root, out_dir):
    rows = [
        {"ID":"A","Description":"Frozen-body reuse (run182704)",
         "Conditions":"library_frozen,library_finetune,library_irrelevant,scratch",
         "Seeds":8,"XOR_cells":32,"n_per_condition":32,
         "Source":"data/exp_A/"},
        {"ID":"B","Description":"Trainable-body causal (run114009)",
         "Conditions":"ft_full,ft_ablate_needed,ft_ablate_other,ft_irrelevant,ft_scratch_matched",
         "Seeds":3,"XOR_cells":12,"n_per_condition":12,
         "Source":"data/exp_B/"},
        {"ID":"C","Description":"Dose-response/coverage (run182704)",
         "Conditions":"8 ablation fractions × 3 seeds × 8 composites",
         "Seeds":3,"XOR_cells":48,"n_per_condition":"variable",
         "Source":"data/exp_A/doseresponse.csv"},
        {"ID":"D","Description":"Interaction timeline (run_timeline)",
         "Conditions":"ft_full,ft_scratch_full,ft_ablate_needed",
         "Seeds":3,"XOR_cells":12,"n_per_condition":12,
         "Source":"data/exp_D/"},
    ]
    write_table(out_dir/"table1_experiment_registry.csv", rows)


# ─── Table 2: Double Dissociation ─────────────────────────────────────────
def table_dissociation(root, out_dir):
    diss_A = _load(root/"data/exp_A/dissociation_by_gate.csv")
    diss_B = _load(root/"data/exp_B/dissociation_by_gate.csv")

    rows = []
    for gate in ['AND','OR','XOR']:
        for src, label in [(diss_A,'Exp A'), (diss_B,'Exp B')]:
            for cond in ['library_frozen','library_finetune',
                         'ft_full','ft_scratch_matched']:
                match = [r for r in src
                         if r['gate']==gate and r['condition']==cond]
                if match:
                    r = match[0]
                    rows.append({
                        'Experiment': label,
                        'Gate': gate,
                        'Condition': cond,
                        'N': r['n'],
                        'Frac_grokked': r['frac_grokked'],
                        'Median_delay': r['median_delay'],
                    })
    write_table(out_dir/"table2_double_dissociation.csv", rows)


# ─── Table 3: Causal Conditions ───────────────────────────────────────────
def table_causal(root, out_dir):
    survival = _load(root/"data/exp_B/survival_by_condition.csv")
    causal   = _load(root/"data/exp_B/causal.csv")

    rows = []
    for row in survival:
        cond = row['condition']
        xor_rows = [r for r in causal
                    if r['condition']==cond and r['gate']=='XOR']
        n_grok = sum(1 for r in xor_rows if r.get('grokked','0')=='1')
        n_total = len(xor_rows)
        rows.append({
            'Condition': cond,
            'XOR_grokked': n_grok,
            'XOR_total': n_total,
            'XOR_grok_rate': f"{n_grok/n_total:.0%}" if n_total else 'N/A',
            'Median_delay': row['median_delay'],
            'CI_lo': row['ci_lo'],
            'CI_hi': row['ci_hi'],
            'Description': {
                'ft_full':              'Pretrained body, all units active',
                'ft_ablate_needed':     'Ablate prerequisite primitive units',
                'ft_ablate_other':      'Ablate non-prerequisite units',
                'ft_ablate_random':     'Ablate random units',
                'ft_irrelevant':        'Pretrained on irrelevant primitives',
                'ft_scratch_matched':   'Random init, matched capacity',
            }.get(cond, cond),
        })
    write_table(out_dir/"table3_causal_conditions.csv", rows)


# ─── Table 4: Latent Variable Summary ─────────────────────────────────────
def table_latent_variables(root, out_dir, numbers: dict):
    rows = [
        {
            'Variable': 'Coverage (A_P)',
            'Type': 'Threshold',
            'Description': 'Pearson |ρ| of linear probe readout with primitive label',
            'Key_result': f"0/144 below 0.9 (Clopper-Pearson upper={numbers.get('cp_upper_0_144','?')})",
            'Interpretation': 'Gates whether emergence occurs; does NOT predict timing',
        },
        {
            'Variable': 'Signal energy (E_P)',
            'Type': 'Timer (preliminary)',
            'Description': 'Fraction of probe weight in top-k surviving units',
            'Key_result': f"Spearman ρ={numbers.get('spearman_rho_energy','?')}, "
                          f"p={numbers.get('spearman_p_energy','?')}, "
                          f"n={numbers.get('spearman_n_energy','?')}, "
                          f"R²≈{numbers.get('r2_energy','?')}",
            'Interpretation': 'Predicts how fast construction proceeds (weak, ~5% variance)',
        },
        {
            'Variable': 'A_PQ trajectory',
            'Type': 'Real-time monitor',
            'Description': 'Interaction probe availability over training',
            'Key_result': f"{numbers.get('construction_leads_n','?')}/11 cases A_PQ leads accuracy, "
                          f"p={numbers.get('construction_leads_p','?'):.4f}",
            'Interpretation': 'Construction phase detectable before performance emerges',
        },
        {
            'Variable': 'B_C (body plasticity)',
            'Type': 'Binary gate',
            'Description': 'Body trainable (1) vs frozen (0)',
            'Key_result': "XOR: 0/32 frozen, 12/12 trainable",
            'Interpretation': 'Categorical gate for construction; does not predict timing',
        },
    ]
    write_table(out_dir/"table4_latent_variables.csv", rows)


# ─── Table 5: Signal Energy Statistics ───────────────────────────────────
def table_signal_energy(root, out_dir, numbers: dict):
    causal = _load(root/"data/exp_B/causal.csv")
    from scipy.stats import spearmanr

    rows_out = []
    for gate in ['AND','OR','XOR']:
        for cond in ['ft_full','ft_ablate_needed','ft_ablate_other','ft_ablate_random']:
            subset = [r for r in causal
                      if r['gate']==gate and r['condition']==cond
                      and r.get('grokked','0')=='1'
                      and r.get('energy_P_before','') not in ('','nan','None')]
            if not subset: continue
            ep   = [float(r['energy_P_before']) for r in subset]
            taus = [float(r['tau']) for r in subset]
            rho, p = spearmanr(ep, taus) if len(ep)>2 else (None, None)
            rows_out.append({
                'Gate': gate,
                'Condition': cond,
                'N': len(subset),
                'E_P_mean': round(np.mean(ep), 3),
                'E_P_std': round(np.std(ep), 3),
                'Tau_mean': round(np.mean(taus)),
                'Tau_std': round(np.std(taus)),
                'Spearman_rho': round(rho, 3) if rho else 'N/A',
                'Spearman_p':   round(p, 4)   if p else 'N/A',
            })

    # Add aggregate row
    xor_all = [r for r in causal
               if r['gate']=='XOR' and r.get('grokked','0')=='1'
               and r.get('energy_P_before','') not in ('','nan','None')]
    if xor_all:
        ep_all   = [float(r['energy_P_before']) for r in xor_all]
        taus_all = [float(r['tau']) for r in xor_all]
        from scipy.stats import spearmanr
        rho_all, p_all = spearmanr(ep_all, taus_all)
        rows_out.append({
            'Gate': 'XOR', 'Condition': 'ALL_CONDITIONS',
            'N': len(xor_all),
            'E_P_mean': round(np.mean(ep_all), 3),
            'E_P_std': round(np.std(ep_all), 3),
            'Tau_mean': round(np.mean(taus_all)),
            'Tau_std': round(np.std(taus_all)),
            'Spearman_rho': round(rho_all, 3),
            'Spearman_p':   round(p_all, 4),
        })

    write_table(out_dir/"table5_signal_energy.csv", rows_out)


# ─── Master ───────────────────────────────────────────────────────────────
def compute_all_tables(root: Path, numbers: dict):
    root    = Path(root)
    out_dir = root / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n─── Generating tables ───────────────────────────────────────\n")
    table_registry(root, out_dir)
    table_dissociation(root, out_dir)
    table_causal(root, out_dir)
    table_latent_variables(root, out_dir, numbers)
    table_signal_energy(root, out_dir, numbers)
    print(f"\n  → All tables saved to {out_dir}")
