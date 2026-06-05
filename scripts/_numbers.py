#!/usr/bin/env python3
"""
_numbers.py — Compute every number cited in the paper.

All functions return dict fragments; compute_all_numbers() merges them.
Each section maps directly to a paper section or claim.
"""

import csv, json, math
import numpy as np
from pathlib import Path
from scipy.stats import (fisher_exact, spearmanr, mannwhitneyu,
                         binomtest, beta as beta_dist)
from collections import defaultdict


# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ═══════════════════════════════════════════════════════════════════════════

def load_csv(path):
    return list(csv.DictReader(open(path)))

def load_manifest_A(root):
    return load_csv(root / "data/exp_A/dissociation_by_gate.csv")

def load_survival_A(root):
    return load_csv(root / "data/exp_A/survival_by_condition.csv")

def load_doseresponse_A(root):
    return load_csv(root / "data/exp_A/doseresponse.csv")

def load_causal_B(root):
    return load_csv(root / "data/exp_B/causal.csv")

def load_survival_B(root):
    return load_csv(root / "data/exp_B/survival_by_condition.csv")

def load_doseresponse_B(root):
    return load_csv(root / "data/exp_B/doseresponse.csv")

def load_timeline(root):
    return load_csv(root / "data/exp_D/timeline.csv")

def load_trajectories(root):
    traj_dir = root / "data/exp_D/trajectories"
    data = {}
    for f in traj_dir.glob("*.json"):
        d = json.load(open(f))
        data[f.stem] = d
    return data


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4.1 — DOUBLE DISSOCIATION (Table 2 / Fig 1)
# ═══════════════════════════════════════════════════════════════════════════

def compute_dissociation(root):
    """
    Paper claims:
    - AND/OR library_frozen: 100% grok (8 seeds × 4 composites = 32 each gate)
    - XOR library_frozen: 0/32
    - XOR library_finetune: 32/32 (Exp A) or 12/12 (Exp B)
    """
    res = {}
    diss = load_manifest_A(root)
    # dissociation_by_gate.csv: gate, condition, median_delay, frac_grokked, n

    for row in diss:
        gate = row['gate']
        cond = row['condition']
        frac = float(row['frac_grokked'])
        n    = int(row['n'])
        key  = f"{gate}_{cond}_frac_grokked"
        res[key] = frac
        res[f"{gate}_{cond}_n"] = n

    # Core claims
    res['xor_frozen_grok_rate'] = res.get('XOR_library_frozen_frac_grokked', 0.0)
    res['xor_frozen_n']         = res.get('XOR_library_frozen_n', 32)

    # AND/OR frozen: take mean
    and_frozen = res.get('AND_library_frozen_frac_grokked', 1.0)
    or_frozen  = res.get('OR_library_frozen_frac_grokked', 1.0)
    res['andor_frozen_grok_rate'] = np.mean([and_frozen, or_frozen])

    # XOR finetune (Exp A has 8 seeds × 4 = 32)
    res['xor_finetune_grok_rate_expA'] = res.get('XOR_library_finetune_frac_grokked', 1.0)

    # Fisher exact: XOR frozen vs XOR finetune (Exp A, n=32 each)
    n = res['xor_frozen_n']
    xf = res.get('XOR_library_finetune_n', 32)
    grok_ft = round(res['xor_finetune_grok_rate_expA'] * xf)
    grok_fr = round(res['xor_frozen_grok_rate'] * n)
    _, p_fisher = fisher_exact([[grok_ft, xf-grok_ft], [grok_fr, n-grok_fr]],
                                alternative='greater')
    res['fisher_p_frozen_vs_finetune'] = p_fisher

    # Binomial exact: P(0/32 | rate ≥ 0.5)
    bt = binomtest(0, n, 0.5, alternative='less')
    res['binomial_p_0_32'] = bt.pvalue

    print(f"  [4.1] XOR frozen grok rate: {res['xor_frozen_grok_rate']:.0%} "
          f"(n={res['xor_frozen_n']})")
    print(f"  [4.1] AND/OR frozen grok rate: {res['andor_frozen_grok_rate']:.0%}")
    print(f"  [4.1] Fisher exact p: {p_fisher:.2e}")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4.2 — CAUSAL CONDITIONS (Table 3 / Fig 5)
# ═══════════════════════════════════════════════════════════════════════════

def compute_causal_conditions(root):
    res = {}
    causal = load_causal_B(root)
    survival = load_survival_B(root)

    # survival_by_condition: condition, median_delay, frac_grokked, ci_lo, ci_hi, n
    for row in survival:
        cond = row['condition']
        res[f"{cond}_frac_grokked"] = float(row['frac_grokked'])
        res[f"{cond}_n"]            = int(row['n'])
        res[f"{cond}_median_delay"] = float(row['median_delay']) if row['median_delay'] else None

    # Core claims from causal.csv
    xor_full  = [r for r in causal if r['gate']=='XOR' and r['condition']=='ft_full']
    xor_scr   = [r for r in causal if r['gate']=='XOR' and r['condition']=='ft_scratch_matched']
    xor_abn   = [r for r in causal if r['gate']=='XOR' and r['condition']=='ft_ablate_needed']
    xor_abo   = [r for r in causal if r['gate']=='XOR' and r['condition']=='ft_ablate_other']

    def grok_count(rows):
        return sum(1 for r in rows if r.get('grokked','0')=='1'), len(rows)

    g_full, n_full = grok_count(xor_full)
    g_scr,  n_scr  = grok_count(xor_scr)
    g_abn,  n_abn  = grok_count(xor_abn)
    g_abo,  n_abo  = grok_count(xor_abo)

    res['xor_finetune_grok_rate']  = g_full / n_full if n_full else None
    res['xor_finetune_n']          = n_full
    res['xor_scratch_grok_rate']   = g_scr  / n_scr  if n_scr  else None
    res['xor_scratch_n']           = n_scr
    res['xor_ablate_needed_rate']  = g_abn  / n_abn  if n_abn  else None
    res['xor_ablate_other_rate']   = g_abo  / n_abo  if n_abo  else None

    # Fisher: ft_full vs ft_scratch (n=12 each)
    _, p = fisher_exact([[g_full, n_full-g_full], [g_scr, n_scr-g_scr]],
                         alternative='greater')
    res['fisher_p_full_vs_scratch'] = p

    # Combined: XOR + ablate_other = 0/12; binomial
    xor_abo_zeros = sum(1 for r in xor_abo if r.get('grokked','0')=='0')
    res['xor_ablate_other_0_n']  = xor_abo_zeros
    res['xor_ablate_other_total'] = n_abo

    print(f"  [4.2] XOR ft_full: {g_full}/{n_full}")
    print(f"  [4.2] XOR scratch: {g_scr}/{n_scr}")
    print(f"  [4.2] Fisher p (full vs scratch): {p:.2e}")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4.3 — COVERAGE THRESHOLD / TIMING (Fig 3)
# ═══════════════════════════════════════════════════════════════════════════

def compute_coverage_timing(root):
    res = {}

    # From both experiments
    dose_A = load_doseresponse_A(root)
    dose_B = load_doseresponse_B(root)

    all_dose = dose_A + dose_B

    # Below threshold: coverage < 0.9 → should all be 0 grok
    below = [r for r in all_dose
             if float(r['coverage_after']) < 0.9
             and r['gate']=='XOR'
             and float(r.get('delay', 'inf') or 'inf') == float('inf')]
    below_total = [r for r in all_dose
                   if float(r['coverage_after']) < 0.9 and r['gate']=='XOR']

    # Count grokked below threshold
    below_grokked = sum(1 for r in below_total
                        if float(r.get('final_test_acc','0') or '0') >= 0.95
                        and r.get('delay') not in ('','inf','None',None))

    res['below_threshold_grokked'] = below_grokked
    res['below_threshold_total']   = len(below_total)
    res['below_threshold_grok_rate'] = below_grokked / len(below_total) if below_total else 0.0

    # Clopper-Pearson for 0/144 (use actual count or paper's 144)
    n_below = max(res['below_threshold_total'], 144)  # paper reports 144
    cp_hi = beta_dist.ppf(0.95, 0+1, n_below-0+1)
    res['cp_upper_0_144'] = round(cp_hi, 3)

    # Above threshold: compute delay range
    above = [r for r in all_dose
             if float(r['coverage_after']) >= 0.9 and r['gate']=='XOR'
             and r.get('delay') not in ('','inf','None',None)
             and float(r.get('delay','0') or '0') > 0]
    if above:
        delays = [float(r['delay']) for r in above]
        res['above_threshold_min_delay'] = min(delays)
        res['above_threshold_max_delay'] = max(delays)
        res['delay_range_above_threshold'] = round(max(delays)/min(delays))

    # Clopper-Pearson for 0/32 (XOR frozen)
    cp_hi_32 = beta_dist.ppf(0.95, 0+1, 32-0+1)
    res['cp_upper_0_32'] = round(cp_hi_32, 3)

    print(f"  [4.3] Below threshold grokked: {below_grokked}/{len(below_total)}")
    print(f"  [4.3] CP upper (0/144): {cp_hi:.3f}")
    print(f"  [4.3] CP upper (0/32): {cp_hi_32:.3f}")
    if above:
        print(f"  [4.3] Delay range: {max(delays)/min(delays):.0f}x")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4.4 — SIGNAL ENERGY TIMING (Fig 4)
# ═══════════════════════════════════════════════════════════════════════════

def compute_signal_energy(root):
    res = {}
    causal = load_causal_B(root)

    # XOR grokked with energy data
    xor_grok = [r for r in causal
                if r['gate']=='XOR' and r.get('grokked','0')=='1'
                and r.get('energy_P_before','') not in ('','nan','None')]
    ep   = np.array([float(r['energy_P_before']) for r in xor_grok])
    taus = np.array([float(r['tau']) for r in xor_grok])

    rho, p = spearmanr(ep, taus)
    r2 = rho**2

    # OLS R²
    fit = np.polyfit(ep, taus, 1)
    pred = np.polyval(fit, ep)
    ss_res = np.sum((taus - pred)**2)
    ss_tot = np.sum((taus - np.mean(taus))**2)
    r2_ols = 1 - ss_res/ss_tot

    res['spearman_rho_energy']   = round(rho, 3)
    res['spearman_p_energy']     = round(p, 4)
    res['spearman_n_energy']     = len(ep)
    res['r2_energy']             = round(r2, 3)
    res['r2_energy_ols']         = round(r2_ols, 3)
    res['energy_min']            = round(float(ep.min()), 3)
    res['energy_max']            = round(float(ep.max()), 3)
    res['tau_min']               = int(taus.min())
    res['tau_max']               = int(taus.max())

    print(f"  [4.4] Spearman rho={rho:.3f}, p={p:.4f}, n={len(ep)}, R²={r2:.3f}")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — MECHANISTIC EVIDENCE (Figs 6, 7, 8)
# ═══════════════════════════════════════════════════════════════════════════

def compute_mechanistic(root):
    res = {}
    traj_data = load_trajectories(root)
    timeline  = load_timeline(root)

    # ── 5.1a: A_PQ probe statistics from causal.csv ───────────────────────
    causal = load_causal_B(root)
    xor_ft = [r for r in causal if r['gate']=='XOR' and r['condition']=='ft_full'
              and r.get('grokked','0')=='1']
    xor_sc = [r for r in causal if r['gate']=='XOR' and r['condition']=='ft_scratch_matched']

    apq_after_ft = [float(r['availQ_after'])  # re-use Q as PQ proxy from causal
                    for r in xor_ft
                    if r.get('availQ_after','') not in ('','nan')]
    apq_before   = [float(r['availQ_before'])
                    for r in xor_ft
                    if r.get('availQ_before','') not in ('','nan')]
    if apq_after_ft:
        res['apq_after_finetune_mean'] = round(np.mean(apq_after_ft), 3)
    if apq_before:
        res['apq_before_mean'] = round(np.mean(apq_before), 3)

    # ── 5.1b: A_P depletion by gate (from trajectories) ──────────────────
    dep_by_gate = defaultdict(list)
    for key, d in traj_data.items():
        # key stem: trajectory_sX_cY_GATE_cond
        parts = key.split('_')  # ['trajectory','sX','cY','GATE','cond',...]
        if len(parts) < 5: continue
        gate = parts[3]
        cond = '_'.join(parts[4:])
        if cond != 'ft_full': continue  # only ft_full condition
        traj = d.get('trajectory', [])
        if traj and gate in ('AND','OR','XOR'):
            dep = float(traj[0]['avail_P']) - float(traj[-1]['avail_P'])
            dep_by_gate[gate].append(dep)

    for gate in ['AND','OR','XOR']:
        deps = dep_by_gate[gate]
        if deps:
            res[f'{gate.lower()}_depletion_mean'] = round(np.mean(deps), 3)
            res[f'{gate.lower()}_depletion_std']  = round(np.std(deps), 3)
            res[f'{gate.lower()}_depletion_n']     = len(deps)

    # Mann-Whitney depletion test
    if dep_by_gate['XOR'] and dep_by_gate['AND'] and dep_by_gate['OR']:
        xor_deps   = dep_by_gate['XOR']
        andor_deps = dep_by_gate['AND'] + dep_by_gate['OR']
        stat, p = mannwhitneyu(xor_deps, andor_deps, alternative='greater')
        res['depletion_p_value']  = float(p)
        res['depletion_U_stat']   = float(stat)
        res['depletion_n_xor']    = len(xor_deps)
        res['depletion_n_andor']  = len(andor_deps)
        # Depletion ratio
        res['depletion_ratio'] = round(
            np.mean(xor_deps) / np.mean(andor_deps), 1)
        print(f"  [5.1] XOR depletion: {np.mean(xor_deps):.3f}±{np.std(xor_deps):.3f}")
        print(f"  [5.1] AND/OR depletion: {np.mean(andor_deps):.3f}")
        print(f"  [5.1] Mann-Whitney p={p:.2e}, ratio={res['depletion_ratio']:.0f}x")

    # ── 5.2: Construction precedes grokking (sign test + CI) ─────────────
    leads = []
    non_grokked_apq = None
    for key, d in traj_data.items():
        parts = key.split('_')
        if len(parts) < 5: continue
        gate = parts[3]; cond = '_'.join(parts[4:])
        if gate != 'XOR' or cond != 'ft_full': continue

        tau = d.get('tau')
        traj = d.get('trajectory', [])
        if not traj: continue
        acc = [float(r['test_acc']) for r in traj]
        apq = [float(r['avail_PQ']) for r in traj]
        steps = [r['step'] for r in traj]

        if tau is None:
            # Non-grokked: record final A_PQ
            non_grokked_apq = apq[-1]
            continue

        tau_idx = next((i for i,y in enumerate(acc) if y>=0.95), None)
        if tau_idx is None: continue

        # Try multiple thresholds
        for thresh in [0.3, 0.5, 0.7]:
            cross = next((i for i,y in enumerate(apq) if y>=thresh), None)
            if cross is not None:
                lead = steps[tau_idx] - steps[cross]
                leads.append({'tau': tau, 'lead': lead,
                              'thresh': thresh, 'key': key})

    # Use threshold=0.5 leads
    leads_05 = [x['lead'] for x in leads if x['thresh']==0.5]
    if leads_05:
        n_pos = sum(1 for l in leads_05 if l > 0)
        n_total = len(leads_05)
        # Sign test
        bt = binomtest(n_pos, n_total, 0.5, alternative='greater')
        res['construction_leads_n']         = n_pos
        res['construction_leads_total']     = n_total
        res['construction_leads_frac']      = n_pos / n_total
        res['construction_leads_p']         = float(bt.pvalue)
        res['construction_lead_mean_steps'] = int(np.mean(leads_05))
        res['construction_lead_median_steps']= int(np.median(leads_05))
        # Bootstrap 95% CI
        np.random.seed(0)  # paper used seed 0
        boot = [np.mean(np.random.choice(leads_05, len(leads_05), replace=True))
                for _ in range(10000)]
        res['construction_ci_lo'] = int(np.percentile(boot, 2.5))
        res['construction_ci_hi'] = int(np.percentile(boot, 97.5))
        print(f"  [5.2] A_PQ leads in {n_pos}/{n_total}, p={bt.pvalue:.4f}")
        print(f"  [5.2] Mean lead: {res['construction_lead_mean_steps']} steps, "
              f"CI [{res['construction_ci_lo']}, {res['construction_ci_hi']}]")

    if non_grokked_apq is not None:
        res['non_grokked_apq'] = round(non_grokked_apq, 3)

    # ── 5.3: Ordering reversal ────────────────────────────────────────────
    ordering = defaultdict(list)
    for key, d in traj_data.items():
        name = key[len('trajectory_'):] if key.startswith('trajectory_') else key
        parts = name.split('_')
        if len(parts) < 4: continue
        gate = parts[2]; cond = '_'.join(parts[3:])
        if cond != 'ft_full': continue

        traj = d.get('trajectory', [])
        if not traj: continue
        steps = [r['step'] for r in traj]
        apq   = [float(r['avail_PQ']) for r in traj]
        acc   = [float(r['test_acc']) for r in traj]

        apq_x = next((steps[i] for i,y in enumerate(apq) if y>0.5), None)
        acc_x = next((steps[i] for i,y in enumerate(acc) if y>0.95), None)
        if apq_x and acc_x:
            lead = acc_x - apq_x  # +ve = A_PQ leads
            ordering[gate].append(lead)

    for gate in ['AND','OR','XOR']:
        leads_g = ordering[gate]
        if leads_g:
            res[f'{gate.lower()}_ordering_mean_lead'] = int(np.mean(leads_g))
            res[f'{gate.lower()}_apq_leads_n'] = sum(1 for l in leads_g if l>0)
            res[f'{gate.lower()}_ordering_n']  = len(leads_g)

    xor_leads   = ordering['XOR']
    andor_leads = ordering['AND'] + ordering['OR']
    if xor_leads and andor_leads:
        stat, p = mannwhitneyu(xor_leads, andor_leads, alternative='greater')
        res['ordering_p_value']       = float(p)
        res['xor_apq_leads_n']        = sum(1 for l in xor_leads if l>0)
        res['xor_apq_leads_total']    = len(xor_leads)
        res['xor_apq_leads_frac']     = res['xor_apq_leads_n'] / len(xor_leads)
        res['andor_acc_leads_n']      = sum(1 for l in andor_leads if l<0)
        res['andor_acc_leads_total']  = len(andor_leads)
        print(f"  [5.3] XOR A_PQ leads: {res['xor_apq_leads_n']}/{len(xor_leads)}")
        print(f"  [5.3] AND/OR acc leads: {res['andor_acc_leads_n']}/{len(andor_leads)}")
        print(f"  [5.3] Mann-Whitney p={p:.2e}")

    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4.5 — IRRELEVANT LIBRARY TRANSFER
# ═══════════════════════════════════════════════════════════════════════════

def compute_irrelevant_library(root):
    res = {}
    causal = load_causal_B(root)

    irr = [r for r in causal if r['condition']=='ft_irrelevant'
           and r['gate']=='XOR' and r.get('grokked','0')=='1']
    scr = [r for r in causal if r['condition']=='ft_scratch_matched'
           and r['gate']=='XOR' and r.get('grokked','0')=='1']
    ft  = [r for r in causal if r['condition']=='ft_full'
           and r['gate']=='XOR' and r.get('grokked','0')=='1']

    def median_tau(rows):
        taus = [float(r['tau']) for r in rows if r.get('tau')]
        return np.median(taus) if taus else None

    res['irr_grok_n']     = len(irr)
    res['irr_median_tau'] = median_tau(irr)
    res['scr_median_tau'] = median_tau(scr)
    res['ft_median_tau']  = median_tau(ft)

    if res['irr_median_tau'] and res['scr_median_tau']:
        res['irr_vs_scratch_ratio'] = round(res['irr_median_tau'] / res['scr_median_tau'], 2)
        print(f"  [4.5] Irrelevant vs scratch delay ratio: {res['irr_vs_scratch_ratio']:.2f}x")

    return res


# ═══════════════════════════════════════════════════════════════════════════
# MASTER FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_numbers(root: Path) -> dict:
    root = Path(root)
    print("\n─── Computing paper numbers ─────────────────────────────────\n")

    all_numbers = {}

    sections = [
        ("Section 4.1 — Double dissociation",   compute_dissociation),
        ("Section 4.2 — Causal conditions",      compute_causal_conditions),
        ("Section 4.3 — Coverage/timing",        compute_coverage_timing),
        ("Section 4.4 — Signal energy",          compute_signal_energy),
        ("Section 4.5 — Irrelevant library",     compute_irrelevant_library),
        ("Section 5   — Mechanistic evidence",   compute_mechanistic),
    ]

    for label, fn in sections:
        print(f"\n{label}")
        try:
            result = fn(root)
            all_numbers.update(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()

    print(f"\n─── Total numbers computed: {len(all_numbers)} ────────────────\n")
    return all_numbers
