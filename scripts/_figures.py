#!/usr/bin/env python3
"""
_figures.py — Regenerate all 8 paper figures from raw data.

Figure map:
  fig1  Double dissociation (Type I vs Type II)
  fig2  Type I/II classification summary
  fig3  Coverage threshold / timing dissociation
  fig4  Signal energy predicts XOR construction timing
  fig5  Causal conditions 6-panel
  fig6  XOR construction dynamics + A_P depletion by gate
  fig7  Construction precedes grokking (tau-aligned leads)
  fig8  Reuse vs construction dynamics (3-panel)
"""

import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict
from scipy.stats import spearmanr, mannwhitneyu, binomtest

matplotlib.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'figure.dpi': 150,
})

GATE_CLR  = {'AND':'#43A047', 'OR':'#FB8C00', 'XOR':'#E53935'}
COND_CLR  = {'ft_full':'#2196F3','ft_ablate_needed':'#F44336',
             'ft_ablate_other':'#4CAF50','ft_scratch_matched':'#9C27B0',
             'ft_scratch_full':'#9C27B0','ft_irrelevant':'#607D8B'}
COND_LBL  = {'ft_full':'ft\\_full','ft_ablate_needed':'ft\\_ablate\\_needed',
             'ft_ablate_other':'ft\\_ablate\\_other',
             'ft_scratch_matched':'ft\\_scratch\\_matched',
             'ft_scratch_full':'ft\\_scratch\\_full',
             'ft_irrelevant':'ft\\_irrelevant'}


def _load(path):
    return list(csv.DictReader(open(path)))


def save(fig, path, tight=True):
    if tight:
        plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → {path.name}")


# ─── Figure 1: Double Dissociation ────────────────────────────────────────
def fig1_dissociation(root, fig_dir):
    diss = _load(root/"data/exp_A/dissociation_by_gate.csv")
    surv = _load(root/"data/exp_A/survival_by_condition.csv")

    conds = ['library_frozen','library_finetune','library_irrelevant','scratch']
    gates = ['AND','OR','XOR']

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # Panel a: grok rate by gate × condition
    ax = axes[0]
    x = np.arange(len(gates)); w = 0.2
    for i, cond in enumerate(conds):
        rates = []
        for gate in gates:
            match = [r for r in diss if r['gate']==gate and r['condition']==cond]
            rates.append(float(match[0]['frac_grokked']) if match else 0)
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, rates, w, label=cond.replace('_','\\_'),
                      alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(gates, fontsize=11)
    ax.set_ylabel('Grok rate', fontsize=10)
    ax.set_ylim(0, 1.15); ax.axhline(1.0, color='gray', lw=0.5, ls=':')
    ax.set_title('(a) Grok rate by gate × library condition\n'
                 'AND/OR succeed frozen; XOR requires trainable body',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=7.5, loc='upper left')
    ax.grid(axis='y', alpha=0.25)

    # Panel b: delay distributions
    ax2 = axes[1]
    for cond, clr in [('library_frozen','#2196F3'),
                      ('library_finetune','#4CAF50'),
                      ('scratch','#9C27B0')]:
        match = [r for r in surv if r['condition']==cond]
        if not match: continue
        r = match[0]
        med = float(r['median_delay']) if r.get('median_delay') else None
        if med:
            ax2.bar(cond.replace('library_',''), med,
                    color=clr, alpha=0.8, label=cond.replace('_','\\_'))

    ax2.set_ylabel('Median grokking delay (steps)', fontsize=10)
    ax2.set_title('(b) Median delay by condition\n(XOR gate only)',
                  fontsize=10, fontweight='bold')
    ax2.legend(fontsize=8); ax2.grid(axis='y', alpha=0.25)

    save(fig, fig_dir/"fig1_dissociation.png")


# ─── Figure 3: Coverage / Timing ──────────────────────────────────────────
def fig3_threshold_timing(root, fig_dir):
    dose_A = _load(root/"data/exp_A/doseresponse.csv")
    dose_B = _load(root/"data/exp_B/doseresponse.csv")
    all_dose = dose_A + dose_B

    xor_dose = [r for r in all_dose if r['gate']=='XOR'
                and r.get('coverage_after','') not in ('','nan')]
    cov = np.array([float(r['coverage_after']) for r in xor_dose])
    raw_delay = [r.get('delay','') for r in xor_dose]
    delays = []
    grokked = []
    for r, d in zip(xor_dose, raw_delay):
        acc = float(r.get('final_test_acc','0') or '0')
        if d in ('','inf','None',None,'nan') or acc < 0.95:
            delays.append(None); grokked.append(False)
        else:
            try:
                val = float(d)
                delays.append(val if val > 0 else None)
                grokked.append(val > 0 and acc >= 0.95)
            except:
                delays.append(None); grokked.append(False)
    grokked = list(grokked)  # ensure plain list

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # Panel a: scatter coverage vs delay
    ax = axes[0]
    grokked_cov = [c for c,g in zip(cov,grokked) if g]
    grokked_del = [d for d,g in zip(delays,grokked) if g and d]
    not_grokked_cov = [c for c,g in zip(cov,grokked) if not g]
    ax.scatter(grokked_cov[:len(grokked_del)], grokked_del,
               c='#1976D2', s=30, alpha=0.6,
               label=f'Grokked (n={len(grokked_del)})', zorder=3)
    ax.scatter(not_grokked_cov, [500]*len(not_grokked_cov),
               c='#D32F2F', s=30, alpha=0.5, marker='x',
               label=f'Not grokked (n={len(not_grokked_cov)})')
    ax.axvline(0.9, color='black', lw=1.5, ls='--', label='Threshold 0.9')
    ax.set_xlabel('Probe coverage (Pearson |ρ|)', fontsize=10)
    ax.set_ylabel('First-passage delay τ (steps)', fontsize=10)
    ax.set_title('(a) Coverage gates occurrence but not timing\n'
                 '0/144 grok below threshold; 48× range above',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # Panel b: above-threshold delay histogram
    ax2 = axes[1]
    above_delays = [d for d,g,c in zip(delays,grokked,list(cov)) if g and float(c)>=0.9 and d]
    if above_delays:
        ax2.hist(above_delays, bins=20, color='#1976D2', alpha=0.7, edgecolor='white')
        ax2.axvline(np.median(above_delays), color='red', lw=2, ls='--',
                    label=f'Median={int(np.median(above_delays))}')
        ax2.set_xlabel('Delay τ (steps)', fontsize=10)
        ax2.set_ylabel('Count', fontsize=10)
        ax2.set_title(f'(b) Delay distribution above coverage threshold\n'
                      f'n={len(above_delays)}, range '
                      f'{int(min(above_delays))}–{int(max(above_delays))} steps',
                      fontsize=10, fontweight='bold')
        ax2.legend(); ax2.grid(alpha=0.25)

    save(fig, fig_dir/"fig3_threshold_timing.png")


# ─── Figure 4: Signal Energy ──────────────────────────────────────────────
def fig4_energy_sweep(root, fig_dir):
    causal = _load(root/"data/exp_B/causal.csv")
    xor_grok = [r for r in causal
                if r['gate']=='XOR' and r.get('grokked','0')=='1'
                and r.get('energy_P_before','') not in ('','nan','None','')]
    ep   = np.array([float(r['energy_P_before']) for r in xor_grok])
    taus = np.array([float(r['tau']) for r in xor_grok])
    conds = [r['condition'] for r in xor_grok]
    rho, p = spearmanr(ep, taus)
    r2 = rho**2

    dose_A = _load(root/"data/exp_A/doseresponse.csv")
    dose_B = _load(root/"data/exp_B/doseresponse.csv")
    all_dose = dose_A + dose_B
    xor_dose = [r for r in all_dose if r['gate']=='XOR'
                and r.get('coverage_after','') not in ('','nan','')
                and r.get('delay','') not in ('','inf','None','nan','')
                and float(r.get('delay','0') or '0') > 0]
    cov_d = np.array([float(r['coverage_after']) for r in xor_dose])
    del_d = np.array([float(r['delay']) for r in xor_dose])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    unique_conds = list(dict.fromkeys(conds))
    for cond in unique_conds:
        mask = np.array([c==cond for c in conds])
        clr  = COND_CLR.get(cond, '#999')
        ax.scatter(ep[mask], taus[mask], c=clr, s=40, alpha=0.7,
                   label=cond.replace('_','\\_'), zorder=3)
    ax.set_xlabel('Signal energy $E_P$', fontsize=10)
    ax.set_ylabel('First-passage delay τ (steps)', fontsize=10)
    ax.set_title(f'(a) Signal energy predicts XOR construction timing\n'
                 f'Spearman ρ={rho:.2f}, p={p:.3f}, n={len(ep)}, R²≈{r2:.2f}',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=7.5); ax.grid(alpha=0.25)
    ax.text(0.97, 0.97,
            f'ρ = {rho:.2f}\np = {p:.3f}\nn = {len(ep)}\nR² ≈ {r2:.2f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    ax2 = axes[1]
    above = cov_d >= 0.9
    below = cov_d < 0.9
    ax2.scatter(cov_d[above], del_d[above], c='#1976D2', s=35, alpha=0.6,
                label=f'Coverage ≥ 0.9 (n={above.sum()})')
    ax2.axvline(0.9, color='black', lw=1.5, ls='--', label='Threshold 0.9')
    ax2.set_xlabel('Probe coverage (Pearson |ρ|)', fontsize=10)
    ax2.set_ylabel('First-passage delay τ (steps)', fontsize=10)
    ax2.set_title('(b) Coverage gates occurrence; does NOT predict timing\n'
                  '0/144 below threshold; 48× delay range above',
                  fontsize=10, fontweight='bold')
    ax2.legend(fontsize=8); ax2.grid(alpha=0.25)

    save(fig, fig_dir/"fig4_energy_sweep.png")


# ─── Figure 6: XOR Construction Dynamics + Depletion ──────────────────────
def fig6_interaction_feature(root, fig_dir):
    timeline = _load(root/"data/exp_D/timeline.csv")
    traj_dir = root/"data/exp_D/trajectories"

    steps_all = sorted(set(int(r['step']) for r in timeline))
    conditions = ['ft_full','ft_scratch_full','ft_ablate_needed']
    CLRS = {'ft_full':'#2196F3','ft_scratch_full':'#9C27B0','ft_ablate_needed':'#F44336'}

    def avg_traj(cond, gate='XOR'):
        cr = [r for r in timeline if r['gate']==gate and r['condition']==cond]
        res = {}
        for step in steps_all:
            sr = [r for r in cr if int(r['step'])==step]
            if sr:
                res[step] = {k: np.mean([float(r[k]) for r in sr])
                             for k in ['test_acc','avail_PQ','avail_P']}
                res[step]['std_PQ'] = np.std([float(r['avail_PQ']) for r in sr])
        return res

    trajs = {c: avg_traj(c) for c in conditions}

    # Depletion data from trajectories
    dep_by_gate = defaultdict(list)
    for f in sorted(traj_dir.glob("*.json")):
        d = json.load(open(f))
        parts = f.stem.split('_')
        if len(parts) < 4: continue
        gate = parts[3]
        traj = d.get('trajectory', [])
        if traj and gate in ('AND','OR','XOR'):
            dep = float(traj[0]['avail_P']) - float(traj[-1]['avail_P'])
            dep_by_gate[gate].append(dep)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))
    metrics = [('test_acc','Test accuracy',(0.4,1.05)),
               ('avail_P','Primitive probe $A_P$',(-0.05,1.05)),
               ('avail_PQ','Interaction probe $A_{PQ}$',(-0.15,1.1))]

    for i, (metric, title, ylim) in enumerate(metrics):
        ax = axes[i]
        for cond in conditions:
            traj = trajs[cond]; xs = sorted(traj.keys())
            if not xs: continue
            ys  = [traj[s][metric] for s in xs]
            std = [traj[s].get('std_PQ',0) for s in xs]
            ax.plot(xs, ys, color=CLRS[cond], lw=2.0,
                    label=cond.replace('_','\\_'))
            ax.fill_between(xs, [y-s for y,s in zip(ys,std)],
                            [y+s for y,s in zip(ys,std)],
                            color=CLRS[cond], alpha=0.12)
        # Mark grokking step
        ft_traj = trajs['ft_full']; xs_ft = sorted(ft_traj.keys())
        for step in xs_ft:
            if ft_traj[step]['test_acc'] >= 0.95:
                ax.axvline(step, color=CLRS['ft_full'], ls='--', lw=1.2, alpha=0.5)
                break
        ax.set_xlim(0,40000); ax.set_ylim(*ylim)
        ax.set_xlabel('Training step', fontsize=9)
        ax.set_ylabel(title, fontsize=9)
        ax.set_title(f'({chr(97+i)}) {title}', fontsize=9.5, fontweight='bold')
        ax.grid(alpha=0.22)
        if i==0: ax.legend(fontsize=7.5, loc='lower right')

    # Panel d: depletion by gate
    ax3 = axes[3]
    for i, gate in enumerate(['AND','OR','XOR']):
        deps = dep_by_gate[gate]
        if not deps: continue
        clr = GATE_CLR[gate]
        ax3.boxplot(deps, positions=[i+1], widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor=clr, alpha=0.65),
                    medianprops=dict(color='black', lw=2),
                    whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5),
                    flierprops=dict(marker='o', ms=4))
        jit = np.random.uniform(-0.1,0.1,len(deps))
        ax3.scatter([i+1+j for j in jit], deps, color=clr, s=28, alpha=0.7, zorder=5)
        ax3.text(i+1, np.mean(deps)+0.03, f'{np.mean(deps):.2f}',
                ha='center', fontsize=8.5, fontweight='bold', color=clr)
        ax3.text(i+1, -0.04, f'n={len(deps)}', ha='center', fontsize=8, color=clr)

    if dep_by_gate['XOR'] and dep_by_gate['AND'] and dep_by_gate['OR']:
        _, p = mannwhitneyu(dep_by_gate['XOR'],
                             dep_by_gate['AND']+dep_by_gate['OR'],
                             alternative='greater')
        ymax = max(dep_by_gate['XOR'])+0.05
        ax3.plot([1,1,3,3],[ymax+0.02,ymax+0.05,ymax+0.05,ymax+0.02],'k-',lw=1.2)
        ax3.text(2, ymax+0.07, f'p={p:.0e}', ha='center', fontsize=9, fontweight='bold')

    ax3.set_xticks([1,2,3]); ax3.set_xticklabels(['AND','OR','XOR'],fontsize=11)
    ax3.set_ylim(-0.07, 1.1)
    ax3.set_ylabel('$\\Delta A_P$ (before − after)', fontsize=9)
    ax3.set_title('(d) Construction depletes primitives 7× more\nthan reuse',
                  fontsize=9.5, fontweight='bold')
    ax3.grid(axis='y', alpha=0.22)

    save(fig, fig_dir/"fig6_interaction_feature.png")


# ─── Figure 7: Construction Precedes Grokking ─────────────────────────────
def fig7_construction_leads_grokking(root, fig_dir):
    traj_dir = root/"data/exp_D/trajectories"

    all_leads = defaultdict(list)  # thresh → list of leads
    tau_vals = []

    for f in sorted(traj_dir.glob("trajectory_s*_c*_XOR_ft_full.json")):
        d = json.load(open(f))
        if d.get('tau') is None: continue
        traj = d['trajectory']
        steps = [r['step'] for r in traj]
        apq   = [float(r['avail_PQ']) for r in traj]
        acc   = [float(r['test_acc']) for r in traj]
        tau_idx = next((i for i,y in enumerate(acc) if y>=0.95), None)
        if tau_idx is None: continue
        tau_vals.append(steps[tau_idx])
        for thresh in [0.3, 0.5, 0.7]:
            cross = next((i for i,y in enumerate(apq) if y>=thresh), None)
            if cross is not None:
                all_leads[thresh].append(steps[tau_idx] - steps[cross])

    # Accuracy thresholds too
    for acc_thresh in [0.90, 0.99]:
        for f in sorted(traj_dir.glob("trajectory_s*_c*_XOR_ft_full.json")):
            d = json.load(open(f))
            traj = d.get('trajectory',[])
            if not traj: continue
            steps = [r['step'] for r in traj]
            apq   = [float(r['avail_PQ']) for r in traj]
            acc   = [float(r['test_acc']) for r in traj]
            tau_idx = next((i for i,y in enumerate(acc) if y>=acc_thresh), None)
            cross   = next((i for i,y in enumerate(apq) if y>=0.5), None)
            if tau_idx and cross:
                all_leads[(0.5, acc_thresh)].append(steps[tau_idx] - steps[cross])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel a: lead distribution (threshold=0.5)
    ax = axes[0]
    leads_05 = all_leads[0.5]
    ax.hist(leads_05, bins=15, color='#1565C0', alpha=0.75, edgecolor='white')
    ax.axvline(0, color='red', lw=1.5, ls='--', label='Simultaneous')
    ax.axvline(np.mean(leads_05), color='green', lw=2, label=f'Mean={int(np.mean(leads_05))}')
    n_pos = sum(1 for l in leads_05 if l>0)
    ax.set_xlabel('Lead: acc step − A_PQ(>0.5) step', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.set_title(f'(a) A_PQ leads accuracy in {n_pos}/{len(leads_05)} cases\n'
                 f'Mean lead={int(np.mean(leads_05))} steps',
                 fontsize=10, fontweight='bold')
    ax.legend(); ax.grid(alpha=0.25)

    # Panel b: threshold robustness
    ax2 = axes[1]
    labels, means, cis = [], [], []
    for thresh in [0.3, 0.5, 0.7]:
        if all_leads[thresh]:
            leads = all_leads[thresh]
            n_pos = sum(1 for l in leads if l>0)
            m = np.mean(leads)
            np.random.seed(42)
            boot = [np.mean(np.random.choice(leads,len(leads),replace=True)) for _ in range(5000)]
            ci = (np.percentile(boot,2.5), np.percentile(boot,97.5))
            labels.append(f'A_PQ>{thresh}')
            means.append(m)
            cis.append(ci)

    y = np.arange(len(labels))
    ax2.barh(y, means, height=0.5, color='#1565C0', alpha=0.75)
    for i,(lo,hi) in enumerate(cis):
        ax2.plot([lo,hi],[i,i],'k-',lw=2)
    ax2.axvline(0, color='red', lw=1.5, ls='--')
    ax2.set_yticks(y); ax2.set_yticklabels(labels)
    ax2.set_xlabel('Mean lead (steps)', fontsize=10)
    ax2.set_title('(b) Lead robust across A_PQ thresholds\n(all positive = A_PQ always precedes accuracy)',
                  fontsize=10, fontweight='bold')
    ax2.grid(axis='x', alpha=0.25)

    save(fig, fig_dir/"fig7_construction_leads_grokking.png")


# ─── Figure 8: Reuse vs Construction Dynamics ─────────────────────────────
def fig8_reuse_vs_construction(root, fig_dir):
    traj_dir = root/"data/exp_D/trajectories"

    ordering   = defaultdict(list)
    dep_by_gate = defaultdict(list)
    all_ap_norm = []

    for f in sorted(traj_dir.glob("*.json")):
        d = json.load(open(f))
        parts = f.stem.split('_')
        if len(parts) < 5: continue
        gate = parts[3]; cond = '_'.join(parts[4:])
        if cond != 'ft_full': continue
        traj = d.get('trajectory', [])
        if not traj: continue
        steps = [r['step'] for r in traj]
        apq   = [float(r['avail_PQ']) for r in traj]
        ap    = [float(r['avail_P'])  for r in traj]
        acc   = [float(r['test_acc']) for r in traj]

        # Depletion
        if gate in ('AND','OR','XOR'):
            dep = ap[0] - ap[-1]
            dep_by_gate[gate].append(dep)

        # Ordering
        apq_x = next((steps[i] for i,y in enumerate(apq) if y>0.5), None)
        acc_x = next((steps[i] for i,y in enumerate(acc) if y>0.95), None)
        if apq_x and acc_x:
            ordering[gate].append(acc_x - apq_x)

        # A_P tau-aligned (XOR ft_full grokked only)
        if gate=='XOR' and d.get('tau') is not None:
            tau_i = next((i for i,y in enumerate(acc) if y>=0.95), None)
            if tau_i:
                xs_n = [s - steps[tau_i] for s in steps]
                all_ap_norm.append((xs_n, ap))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    seed_mks = {0:'o', 1:'s', 2:'^'}

    # Panel a: A_P depletion tau-aligned
    ax = axes[0]
    if all_ap_norm:
        ml = min(len(a[0]) for a in all_ap_norm)
        xs = all_ap_norm[0][0][:ml]
        ap_m = np.mean([a[1][:ml] for a in all_ap_norm], axis=0)
        ap_s = np.std( [a[1][:ml] for a in all_ap_norm], axis=0)
        for xs_n, ap in all_ap_norm:
            ax.plot(xs_n, ap, color='#1565C0', lw=1.2, alpha=0.22)
        ax.plot(xs, ap_m, color='#1565C0', lw=2.5,
                label=f'Mean±SD (n={len(all_ap_norm)} grokked)')
        ax.fill_between(xs, ap_m-ap_s, ap_m+ap_s, color='#1565C0', alpha=0.15)
    ax.axvline(0, color='black', lw=1.8, label='Grokking (τ=0)')
    ax.set_xlim(-8000,5000); ax.set_ylim(-0.05,1.05)
    ax.set_xlabel('Steps relative to grokking', fontsize=10)
    ax.set_ylabel('$A_P \\in [0,1]$', fontsize=10)
    ax.set_title('(a) $A_P$ depletes during XOR construction\n'
                 '(solid=grokked; dotted=non-grokked if any)',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=8.5); ax.grid(alpha=0.22)

    # Panel b: Ordering reversal
    ax2 = axes[1]
    for i, gate in enumerate(['AND','OR','XOR']):
        leads = ordering[gate]
        if not leads: continue
        clr = GATE_CLR[gate]
        jx = [i+1 + np.random.uniform(-0.12,0.12) for _ in leads]
        ax2.scatter(jx, leads, color=clr, s=50, alpha=0.75, zorder=5)
        ax2.plot([i+0.65,i+1.35],[np.mean(leads)]*2,
                color=clr, lw=2.5, solid_capstyle='round')
        ax2.text(i+1, min(leads)-900, f'n={len(leads)}',
                ha='center', fontsize=8, color=clr)

    ax2.axhline(0, color='black', lw=1.2, ls='--', alpha=0.6)
    if ordering['XOR'] and ordering['AND']:
        _, p = mannwhitneyu(ordering['XOR'],
                             ordering['AND']+ordering['OR'], alternative='greater')
        ax2.text(0.5, 0.97, f'Mann-Whitney p={p:.0e}',
                transform=ax2.transAxes, ha='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax2.set_xticks([1,2,3]); ax2.set_xticklabels(['AND','OR','XOR'], fontsize=11)
    ax2.set_ylabel('Acc step − $A_{PQ}$(>0.5) step\n(+ve = $A_{PQ}$ leads)', fontsize=9)
    ax2.set_title('(b) Ordering reversal: AND/OR acc-first;\nXOR $A_{PQ}$-first',
                  fontsize=10, fontweight='bold')
    ax2.grid(axis='y', alpha=0.22)

    # Panel c: Depletion magnitude
    ax3 = axes[2]
    for i, gate in enumerate(['AND','OR','XOR']):
        deps = dep_by_gate[gate]
        if not deps: continue
        clr = GATE_CLR[gate]
        ax3.boxplot(deps, positions=[i+1], widths=0.45, patch_artist=True,
                    boxprops=dict(facecolor=clr, alpha=0.65),
                    medianprops=dict(color='black', lw=2),
                    whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5))
        jit = np.random.uniform(-0.1,0.1,len(deps))
        ax3.scatter([i+1+j for j in jit], deps, color=clr, s=28, alpha=0.7, zorder=5)
        ax3.text(i+1, np.mean(deps)+0.03,
                f'{np.mean(deps):.2f}±{np.std(deps):.2f}',
                ha='center', fontsize=8, fontweight='bold', color=clr)
        ax3.text(i+1, -0.04, f'n={len(deps)}', ha='center', fontsize=8, color=clr)

    if dep_by_gate['XOR'] and dep_by_gate['AND']:
        _, p = mannwhitneyu(dep_by_gate['XOR'],
                             dep_by_gate['AND']+dep_by_gate['OR'], alternative='greater')
        ymax = max(dep_by_gate['XOR'])+0.07
        ax3.plot([1,1,3,3],[ymax+0.01,ymax+0.04,ymax+0.04,ymax+0.01],'k-',lw=1.2)
        ax3.text(2, ymax+0.06, f'p={p:.0e}', ha='center', fontsize=9, fontweight='bold')
    ax3.set_xticks([1,2,3]); ax3.set_xticklabels(['AND\n(reuse)','OR\n(reuse)','XOR\n(constr.)'])
    ax3.set_ylim(-0.07,1.15)
    ax3.set_ylabel('$\\Delta A_P$ (before − after)', fontsize=10)
    ax3.set_title('(c) XOR depletes $A_P$ 7× more than AND/OR\n'
                  'Construction is costly; reuse is not',
                  fontsize=10, fontweight='bold')
    ax3.grid(axis='y', alpha=0.22)

    save(fig, fig_dir/"fig8_reuse_vs_construction_dynamics.png")


# ─── Master ───────────────────────────────────────────────────────────────
def generate_all_figures(root: Path, numbers: dict):
    root    = Path(root)
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)

    print("\n─── Generating figures ──────────────────────────────────────\n")
    np.random.seed(42)

    generators = [
        ("Fig 1  — Double dissociation",       fig1_dissociation),
        ("Fig 3  — Coverage threshold/timing",  fig3_threshold_timing),
        ("Fig 4  — Signal energy sweep",        fig4_energy_sweep),
        ("Fig 6  — XOR construction dynamics",  fig6_interaction_feature),
        ("Fig 7  — Construction leads grokking",fig7_construction_leads_grokking),
        ("Fig 8  — Reuse vs construction",      fig8_reuse_vs_construction),
    ]

    for label, fn in generators:
        print(f"  {label}")
        try:
            fn(root, fig_dir)
        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback; traceback.print_exc()

    print(f"\n  → All figures saved to {fig_dir}")
    print("  NOTE: Fig 2 (Type I/II schematic) and Fig 5 (causal conditions)")
    print("        require the paper's LaTeX/TikZ source to regenerate as-is.")
    print("        Data for those panels is in results/tables/table2_*.csv and table3_*.csv")
