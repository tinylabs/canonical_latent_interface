#!/usr/bin/env python3
"""Aggregate independent latent-ABI runs without third-party dependencies."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', type=Path, help='paths to results.json files')
    args = ap.parse_args()

    by_regime = {}
    for path in args.runs:
        doc = json.loads(path.read_text())
        for r in doc['results']:
            by_regime.setdefault(r['regime'], []).append(r)

    print('regime,n,native_mean,swapped_mean,swap_penalty_mean,swap_penalty_sd,combo_std_mean')
    for regime in sorted(by_regime):
        rows = by_regime[regime]
        penalties = [float(r['reasoner_swap_penalty']) for r in rows]
        sd = stdev(penalties) if len(penalties) > 1 else float('nan')
        print(','.join([
            regime,
            str(len(rows)),
            f"{mean(float(r['native_mean']) for r in rows):.6f}",
            f"{mean(float(r['reasoner_swapped_mean']) for r in rows):.6f}",
            f"{mean(penalties):.6f}",
            f"{sd:.6f}",
            f"{mean(float(r['all_combinations_std']) for r in rows):.6f}",
        ]))


if __name__ == '__main__':
    main()
