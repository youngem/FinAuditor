"""
Rubrics Agreement Analysis
Computes MAE (Mean Absolute Error) and Exact Match Rate
between system Rubrics scores and human Likert scores.

Usage:
    python rubrics_agreement.py
    python rubrics_agreement.py --experiment fincritic_full_rubrics
"""

import os
import re
import glob
import logging
import numpy as np
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_PATH = "re/results"
QUALITY_DIMS = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]

# Regex patterns
RUBRICS_SCORE_PATTERN = re.compile(
    r'<Dimension name="(\w+)" score="(\d+)">', re.IGNORECASE
)
HUMAN_QUALITY_PATTERNS = {
    "Clarity": re.compile(r"<Clarity>([\d.]+)</Clarity>", re.IGNORECASE),
    "Logic": re.compile(r"<Logic>([\d.]+)</Logic>", re.IGNORECASE),
    "Persuasiveness": re.compile(r"<Persuasiveness>([\d.]+)</Persuasiveness>", re.IGNORECASE),
    "Readability": re.compile(r"<Readability>([\d.]+)</Readability>", re.IGNORECASE),
    "Usefulness": re.compile(r"<Usefulness>([\d.]+)</Usefulness>", re.IGNORECASE),
}
REPORT_ID_PATTERN = re.compile(r"<ReportID>(.*?)</ReportID>", re.IGNORECASE)
TICKER_PATTERN = re.compile(r"<Ticker>(.*?)</Ticker>", re.IGNORECASE)


def load_scores(results_dir: str, experiment: str) -> List[Dict]:
    """Load rubrics and human scores from XML files."""
    exp_dir = os.path.join(results_dir, experiment)
    if not os.path.exists(exp_dir):
        logger.error(f"Directory not found: {exp_dir}")
        return []

    xml_files = glob.glob(os.path.join(exp_dir, "*.xml"))
    records = []

    for filepath in xml_files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception:
            continue

        # Check if has rubrics
        rubrics_matches = RUBRICS_SCORE_PATTERN.findall(content)
        if not rubrics_matches:
            continue

        # Metadata
        m = REPORT_ID_PATTERN.search(content)
        report_id = m.group(1).strip() if m else ""
        m = TICKER_PATTERN.search(content)
        ticker = m.group(1).strip() if m else ""

        # Parse rubrics scores
        rubrics = {name: int(score) for name, score in rubrics_matches}

        # Parse human scores
        human = {}
        for dim, pattern in HUMAN_QUALITY_PATTERNS.items():
            m = pattern.search(content)
            if m:
                human[dim] = float(m.group(1))

        # Only include if both rubrics and human scores exist
        if rubrics and human:
            records.append({
                "report_id": report_id,
                "ticker": ticker,
                "rubrics": rubrics,
                "human": human,
            })

    logger.info(f"Loaded {len(records)} files with both rubrics and human scores")
    return records


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default=RESULTS_PATH)
    parser.add_argument("--experiment", type=str, default="fincritic_full_rubrics")
    args = parser.parse_args()

    records = load_scores(args.results_dir, args.experiment)
    if not records:
        print("No data found. Check experiment directory.")
        return

    n = len(records)

    # ============================================================
    # 1. Per-dimension MAE and Exact Match
    # ============================================================
    print("\n" + "=" * 80)
    print(f"RUBRICS AGREEMENT ANALYSIS (N={n})")
    print("=" * 80)
    print(f"\n  {'Dimension':<18} {'MAE':>8} {'Exact Match':>13} {'Within ±1':>11} {'Sys Avg':>9} {'Human Avg':>11}")
    print(f"  {'-'*18} {'-'*8} {'-'*13} {'-'*11} {'-'*9} {'-'*11}")

    all_mae = []
    all_exact = []
    all_within1 = []

    for dim in QUALITY_DIMS:
        sys_scores = []
        hum_scores = []
        for r in records:
            s = r["rubrics"].get(dim)
            h = r["human"].get(dim)
            if s is not None and h is not None:
                sys_scores.append(s)
                hum_scores.append(h)

        if not sys_scores:
            print(f"  {dim:<18} {'N/A':>8} {'N/A':>13} {'N/A':>11} {'N/A':>9} {'N/A':>11}")
            continue

        errors = [abs(s - h) for s, h in zip(sys_scores, hum_scores)]
        mae = np.mean(errors)
        exact_match = sum(1 for e in errors if e == 0) / len(errors) * 100
        within_1 = sum(1 for e in errors if e <= 1) / len(errors) * 100
        sys_avg = np.mean(sys_scores)
        hum_avg = np.mean(hum_scores)

        all_mae.append(mae)
        all_exact.append(exact_match)
        all_within1.append(within_1)

        print(f"  {dim:<18} {mae:>8.2f} {exact_match:>12.1f}% {within_1:>10.1f}% {sys_avg:>9.2f} {hum_avg:>11.2f}")

    # Overall
    if all_mae:
        print(f"  {'-'*18} {'-'*8} {'-'*13} {'-'*11} {'-'*9} {'-'*11}")
        print(f"  {'OVERALL':<18} {np.mean(all_mae):>8.2f} {np.mean(all_exact):>12.1f}% {np.mean(all_within1):>10.1f}%")

    # ============================================================
    # 2. Distribution of errors
    # ============================================================
    print("\n" + "=" * 80)
    print("ERROR DISTRIBUTION (|System - Human|)")
    print("=" * 80)

    all_errors = []
    for r in records:
        for dim in QUALITY_DIMS:
            s = r["rubrics"].get(dim)
            h = r["human"].get(dim)
            if s is not None and h is not None:
                all_errors.append(abs(s - h))

    if all_errors:
        from collections import Counter
        error_dist = Counter(int(e) for e in all_errors)
        total_e = len(all_errors)
        print(f"\n  {'|Error|':>10} {'Count':>8} {'%':>8} {'Cumulative':>12}")
        print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*12}")
        cumulative = 0
        for err_val in sorted(error_dist.keys()):
            count = error_dist[err_val]
            pct = count / total_e * 100
            cumulative += pct
            print(f"  {err_val:>10} {count:>8} {pct:>7.1f}% {cumulative:>11.1f}%")

    # ============================================================
    # 3. Per-report detail (show disagreements)
    # ============================================================
    print("\n" + "=" * 80)
    print("LARGEST DISAGREEMENTS (|System - Human| >= 2)")
    print("=" * 80)

    disagreements = []
    for r in records:
        for dim in QUALITY_DIMS:
            s = r["rubrics"].get(dim)
            h = r["human"].get(dim)
            if s is not None and h is not None and abs(s - h) >= 2:
                disagreements.append({
                    "report_id": r["report_id"],
                    "ticker": r["ticker"],
                    "dimension": dim,
                    "system": s,
                    "human": h,
                    "diff": s - h,
                })

    if disagreements:
        disagreements.sort(key=lambda x: abs(x["diff"]), reverse=True)
        print(f"\n  {'Report':<12} {'Ticker':<8} {'Dimension':<18} {'System':>8} {'Human':>8} {'Diff':>8}")
        print(f"  {'-'*12} {'-'*8} {'-'*18} {'-'*8} {'-'*8} {'-'*8}")
        for d in disagreements[:20]:
            print(f"  {d['report_id']:<12} {d['ticker']:<8} {d['dimension']:<18} {d['system']:>8} {d['human']:>8.0f} {d['diff']:>+8}")
    else:
        print("  No disagreements >= 2 found.")

    # ============================================================
    # 4. Bias analysis (system vs human tendency)
    # ============================================================
    print("\n" + "=" * 80)
    print("BIAS ANALYSIS (System - Human)")
    print("=" * 80)

    for dim in QUALITY_DIMS:
        diffs = []
        for r in records:
            s = r["rubrics"].get(dim)
            h = r["human"].get(dim)
            if s is not None and h is not None:
                diffs.append(s - h)
        if diffs:
            mean_bias = np.mean(diffs)
            direction = "overestimates" if mean_bias > 0 else "underestimates" if mean_bias < 0 else "matches"
            print(f"  {dim:<18}: mean bias = {mean_bias:>+.2f} (system {direction} human)")

    # ============================================================
    # Save to CSV
    # ============================================================
    try:
        import csv
        output_path = os.path.join(args.results_dir, f"rubrics_agreement_{args.experiment}.csv")
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["report_id", "ticker", "dimension", "system_score", "human_score", "abs_error"])
            for r in records:
                for dim in QUALITY_DIMS:
                    s = r["rubrics"].get(dim)
                    h = r["human"].get(dim)
                    if s is not None and h is not None:
                        writer.writerow([r["report_id"], r["ticker"], dim, s, h, abs(s - h)])
        print(f"\nDetailed results saved to: {output_path}")
    except Exception as e:
        logger.error(f"Failed to save: {e}")


if __name__ == "__main__":
    main()