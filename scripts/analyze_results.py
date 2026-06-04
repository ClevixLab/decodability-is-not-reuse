#!/usr/bin/env python3
"""
analyze_results.py  —  Reproduce all numbers, tables, and statistics
reported in "Decodability Is Not Reuse" (v6).

Usage:
    python analyze_results.py --run1 <path_to_114009> --run2 <path_to_182704>

Outputs:
    results/paper_numbers.json   — all reported statistics
    results/table1_reuse.csv     — Table 1 (frozen-body reuse)
    results/table2_causal.csv    — Table 2 (causal body-plasticity)
"""
import csv, json, os, argparse
import numpy as np
from scipy.stats import spearmanr, fisher_exact

def load_csv(path):
    with open(path) as f: return list(csv.DictReader(f))

def wilson_ci(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2/n
    center = (p + z**2/(2*n)) / denom
    margin = (z * np.sqrt(p*(1-p)/n + z**2/(4*n**2))) / denom
    return max(0, center-margin), min(1, center+margin)

def main(run1_dir, run2_dir):
    R1 = run1_dir
    R2 = run2_dir
    os.makedirs('results', exist_ok=True)
    numbers = {}

    # ── Exp 1: Frozen-body reuse (run182704, 8 seeds) ──────────────────
    print("=== Experiment 1: Frozen-body reuse (8 seeds) ===")
    diss = load_csv(os.path.join(R2, 'dissociation_by_gate.csv'))
    table1 = []
    for gate in ['AND','OR','XOR']:
        for cond in ['library_frozen','library_ablate_needed','library_ablate_other']:
            r = next((x for x in diss if x['gate']==gate and x['condition']==cond), None)
            if r:
                k = round(float(r['frac_grokked']) * int(r['n']))
                n = int(r['n'])
                numbers[f"{gate}_{cond}"] = {'k':k,'n':n,'frac':float(r['frac_grokked'])}
                table1.append({'gate':gate,'condition':cond,'k':k,'n':n,'frac':float(r['frac_grokked'])})
                print(f"  {gate} {cond}: {k}/{n} ({float(r['frac_grokked'])*100:.1f}%)")

    # ── Exp 2: Causal body-plasticity (run114009, 3 seeds) ─────────────
    print("\n=== Experiment 2: Causal body-plasticity (3 seeds) ===")
    causal = load_csv(os.path.join(R1, 'causal.csv'))
    table2 = []
    for gate in ['AND','OR','XOR']:
        for cond in ['ft_full','ft_ablate_needed','ft_ablate_other',
                     'ft_ablate_random','ft_scratch_matched']:
            rows = [r for r in causal if r['gate']==gate and r['condition']==cond]
            grokked = [r for r in rows if r['grokked']=='1']
            k, n = len(grokked), len(rows)
            taus = [float(r['tau']) for r in grokked if r.get('tau','') not in ('','nan')]
            med = np.median(taus) if taus else None
            ci_lo, ci_hi = wilson_ci(k, n)
            numbers[f"{gate}_{cond}"] = {'k':k,'n':n,'frac':k/n if n else 0,'median_tau':med}
            table2.append({'gate':gate,'condition':cond,'k':k,'n':n,
                           'frac':k/n if n else 0,'median_tau':med,
                           'ci_lo':ci_lo,'ci_hi':ci_hi})
            print(f"  {gate} {cond}: {k}/{n}  tau={med}")

    # Fisher exact
    k1 = numbers['XOR_ft_scratch_matched']['k']; n1 = numbers['XOR_ft_scratch_matched']['n']
    k2 = numbers['XOR_ft_ablate_other']['k'];    n2 = numbers['XOR_ft_ablate_other']['n']
    _, p_fisher = fisher_exact([[k1,n1-k1],[k2,n2-k2]])
    numbers['fisher_scratch_vs_ablate_other'] = float(p_fisher)
    print(f"\n  Fisher (scratch vs ablate_other): p={p_fisher:.2e}")

    # ── Dose-response / Coverage threshold ─────────────────────────────
    print("\n=== Coverage threshold ===")
    dose = load_csv(os.path.join(R2, 'doseresponse.csv'))
    below = [r for r in dose if float(r['coverage_after']) < 0.9]
    above_grok = [r for r in dose if float(r['coverage_after']) >= 0.9
                  and r.get('delay','') not in ('','None','nan','0')
                  and float(r.get('delay',0)) > 0]
    taus3 = sorted([float(r['delay']) for r in above_grok])
    numbers['coverage_n_below_0_9'] = len(below)
    numbers['coverage_n_total']     = len(dose)
    numbers['coverage_wilson_ci_hi'] = wilson_ci(0, len(below))[1]
    numbers['delay_min'] = min(taus3) if taus3 else None
    numbers['delay_max'] = max(taus3) if taus3 else None
    numbers['delay_ratio'] = max(taus3)/min(taus3) if taus3 else None
    print(f"  Below 0.9: {len(below)}/{len(dose)} grok=0  CI_hi={numbers['coverage_wilson_ci_hi']*100:.1f}%")
    print(f"  Delay range: {min(taus3):.0f}–{max(taus3):.0f}  ({numbers['delay_ratio']:.1f}×)")

    # ── Signal energy ───────────────────────────────────────────────────
    print("\n=== Signal energy timing predictor ===")
    xor_main = [r for r in causal
                if r['gate']=='XOR' and r['grokked']=='1'
                and r['condition'] in ['ft_full','ft_ablate_needed',
                                       'ft_ablate_other','ft_ablate_random']
                and r.get('energy_P_before','') not in ('','nan')]
    ep   = np.array([float(r['energy_P_before']) for r in xor_main])
    taus4 = np.array([float(r['tau'])             for r in xor_main])
    rho, pv = spearmanr(ep, taus4)
    numbers['signal_energy_rho'] = float(rho)
    numbers['signal_energy_p']   = float(pv)
    numbers['signal_energy_n']   = len(xor_main)
    print(f"  rho={rho:.3f}  p={pv:.4f}  n={len(xor_main)}")

    # ── Ablate-needed delay ratio ───────────────────────────────────────
    t_full = np.median([float(r['tau']) for r in causal
                        if r['gate']=='XOR' and r['condition']=='ft_full' and r['grokked']=='1'])
    t_abn  = np.median([float(r['tau']) for r in causal
                        if r['gate']=='XOR' and r['condition']=='ft_ablate_needed' and r['grokked']=='1'])
    numbers['ablate_needed_delay_ratio'] = float(t_abn / t_full)
    print(f"\n  Ablate-needed delay ratio: {t_abn/t_full:.2f}×")

    # ── Save ─────────────────────────────────────────────────────────────
    with open('results/paper_numbers.json','w') as f:
        json.dump(numbers, f, indent=2, default=str)
    with open('results/table1_reuse.csv','w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['gate','condition','k','n','frac'])
        w.writeheader(); w.writerows(table1)
    with open('results/table2_causal.csv','w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['gate','condition','k','n','frac','median_tau','ci_lo','ci_hi'])
        w.writeheader(); w.writerows(table2)
    print("\n✓ results/paper_numbers.json")
    print("✓ results/table1_reuse.csv")
    print("✓ results/table2_causal.csv")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run1', default='data/run114009')
    p.add_argument('--run2', default='data/run182704')
    args = p.parse_args()
    main(args.run1, args.run2)
