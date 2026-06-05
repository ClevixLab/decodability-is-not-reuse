#!/usr/bin/env python3
"""
reproduce_all.py
================
Master reproduction script for:
  "Decodability Is Not Reuse: Linear Probes, Feature Construction,
   and Compositional Emergence"
  Truong Xuan Khanh, Doan Hoang Viet, Luu Duc Trung (2026)

Usage
-----
    python scripts/reproduce_all.py              # numbers + tables + figures
    python scripts/reproduce_all.py --numbers    # numbers + tables only
    python scripts/reproduce_all.py --figures    # figures only
    python scripts/reproduce_all.py --check      # verify all numbers match paper

Output
------
    results/paper_numbers.json   — every number cited in the paper
    results/tables/              — CSV for every table
    figures/fig1_*.png … fig8_*  — all 8 figures (regenerated)
"""

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _numbers import compute_all_numbers
from _tables  import compute_all_tables
from _figures import generate_all_figures

# ── Expected values from published paper (for --check) ───────────────────
PAPER_VALUES = {
    # Abstract / core claims
    "xor_frozen_grok_rate":         0.0,     # 0/32
    "xor_frozen_n":                 32,
    "andor_frozen_grok_rate":       1.0,     # 100%
    "xor_finetune_grok_rate":       1.0,     # 12/12
    "xor_scratch_grok_rate":        0.0,     # 0/32
    "below_threshold_grok_rate":    0.0,     # 0/144
    "delay_range_above_threshold":  48,      # 48x
    "spearman_rho_energy":         -0.22,
    "spearman_p_energy":            0.045,
    "spearman_n_energy":            84,
    "r2_energy":                    0.05,
    # Construction precedes grokking
    "construction_leads_n":         11,
    "construction_leads_frac":      11/11,
    "construction_leads_p":         0.0005,
    "construction_lead_mean_steps": 4295,
    "construction_ci_lo":           1812,
    "construction_ci_hi":           6875,
    # A_P depletion
    "xor_depletion_mean":           0.670,
    "xor_depletion_std":            0.107,
    "and_depletion_mean":           0.089,
    "or_depletion_mean":            0.094,
    "depletion_p_value":            7.3e-7,
    "depletion_n_xor":              12,
    "depletion_n_andor":            24,
    # Ordering reversal
    "xor_apq_leads_n":              11,
    "xor_apq_leads_frac":           11/11,
    "andor_acc_leads_n":            20,
    "andor_acc_leads_total":        24,
    "ordering_p_value":             1.9e-7,
    # Clopper-Pearson
    "cp_upper_0_32":                0.087,
    "cp_upper_0_144":               0.020,
}

def check_numbers(computed: dict) -> bool:
    """Verify computed numbers match paper values within tolerance."""
    all_ok = True
    tol = 0.05   # 5% relative tolerance for floats

    print("\n=== CHECKING ALL PAPER NUMBERS ===\n")
    for key, expected in PAPER_VALUES.items():
        if key not in computed:
            print(f"  MISSING  {key}")
            all_ok = False
            continue
        got = computed[key]
        if isinstance(expected, float):
            if expected == 0.0:
                ok = abs(got) < 1e-6
            else:
                ok = abs(got - expected) / abs(expected) < tol
        else:
            ok = (got == expected)
        status = "✓" if ok else "✗"
        if not ok:
            print(f"  {status} {key}: expected={expected}, got={got}")
            all_ok = False
        else:
            print(f"  {status} {key} = {got}")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Reproduce all paper results")
    parser.add_argument("--numbers", action="store_true",
                        help="Compute numbers and tables only")
    parser.add_argument("--figures", action="store_true",
                        help="Generate figures only")
    parser.add_argument("--check",   action="store_true",
                        help="Verify numbers match paper")
    args = parser.parse_args()

    do_numbers = args.numbers or (not args.figures)
    do_figures = args.figures or (not args.numbers)

    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "figures").mkdir(parents=True, exist_ok=True)

    computed = {}

    if do_numbers:
        print("=" * 60)
        print("STEP 1 — Computing all paper numbers and tables")
        print("=" * 60)
        computed = compute_all_numbers(ROOT)
        compute_all_tables(ROOT, computed)
        out = ROOT / "results" / "paper_numbers.json"
        out.write_text(json.dumps(computed, indent=2, default=str))
        print(f"\n  → Saved: {out}")

    if args.check:
        if not computed:
            computed = json.loads(
                (ROOT / "results" / "paper_numbers.json").read_text())
        ok = check_numbers(computed)
        sys.exit(0 if ok else 1)

    if do_figures:
        print("\n" + "=" * 60)
        print("STEP 2 — Generating all 8 figures")
        print("=" * 60)
        if not computed:
            computed = json.loads(
                (ROOT / "results" / "paper_numbers.json").read_text())
        generate_all_figures(ROOT, computed)

    print("\n✓ Done. Check results/ and figures/ directories.")


if __name__ == "__main__":
    main()
