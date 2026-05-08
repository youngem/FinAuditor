"""
Analyze rubrics scores against human quality scores.

Supports both:
1. Binary yes/no rubrics: <RubricsEvaluation mode="binary">, final 1-7 scale
2. Weighted rubrics: each item is 0-10, final dimension score is converted to 1-7

Examples:
  python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted7
  python rubrics_analysis.py --results-dir results/rubrics_dual --mode binary
  python rubrics_analysis.py --results-dir results/rubrics_dual --save-csv
"""
import argparse
import csv
import glob
import os
import re
from typing import Dict, List

import numpy as np
from scipy import stats


DIMS = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]


def _safe_float(value, default=None):
    try:
        return float(value)
    except Exception:
        return default


def _extract_block(content: str, tag: str) -> str:
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", content, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else ""


def parse_file(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    report_id_match = re.search(r"<ReportID>(.*?)</ReportID>", content, re.IGNORECASE)
    report_id = report_id_match.group(1).strip() if report_id_match else os.path.basename(path)

    quality_block = _extract_block(content, "QualityScores")
    binary_block = _extract_block(content, "RubricsEvaluation")
    weighted_block = _extract_block(content, "WeightedRubricsEvaluation")

    human = {}
    binary = {}
    weighted10 = {}
    weighted7 = {}

    for dim in DIMS:
        hm = re.search(rf"<{dim}>([\d.]+)</{dim}>", quality_block, re.IGNORECASE)
        if hm:
            human[dim] = _safe_float(hm.group(1))

        # Binary yes/no rubrics, already on 1-7 scale.
        bm = re.search(
            rf'<Dimension\s+name="{dim}"\s+score="([\d.]+)"',
            binary_block,
            re.IGNORECASE,
        )
        if bm:
            binary[dim] = _safe_float(bm.group(1))

        # Weighted rubrics: each item is 0-10, final dimension score is 1-7.
        wm = re.search(
            rf'<Dimension\s+name="{dim}"[^>]*score10="([\d.]+)"[^>]*score7_equivalent="([\d.]+)"',
            weighted_block,
            re.IGNORECASE,
        )
        if wm:
            weighted10[dim] = _safe_float(wm.group(1))
            weighted7[dim] = _safe_float(wm.group(2))

    return {
        "report_id": report_id,
        "human": human,
        "binary": binary,
        "weighted10": weighted10,
        "weighted7": weighted7,
    }


def load_records(results_dir: str) -> List[Dict]:
    paths = sorted(glob.glob(os.path.join(results_dir, "*.xml")))
    records = []
    for path in paths:
        try:
            records.append(parse_file(path))
        except Exception as exc:
            print(f"[WARN] failed to parse {path}: {exc}")
    return records


def summarize(records: List[Dict], mode: str) -> List[Dict]:
    rows = []

    for dim in DIMS:
        sys_scores = []
        human_scores = []

        for rec in records:
            sys_score = rec.get(mode, {}).get(dim)
            human_score = rec.get("human", {}).get(dim)
            if sys_score is None or human_score is None or human_score <= 0:
                continue
            sys_scores.append(float(sys_score))
            human_scores.append(float(human_score))

        n = len(sys_scores)
        if n == 0:
            rows.append({"Dimension": dim, "N": 0})
            continue

        sys_arr = np.array(sys_scores, dtype=float)
        hum_arr = np.array(human_scores, dtype=float)
        diff = sys_arr - hum_arr

        if n >= 3 and len(set(sys_scores)) > 1 and len(set(human_scores)) > 1:
            spearman_r, spearman_p = stats.spearmanr(sys_arr, hum_arr)
            pearson_r, pearson_p = stats.pearsonr(sys_arr, hum_arr)
            kendall_tau, kendall_p = stats.kendalltau(sys_arr, hum_arr)
        else:
            spearman_r = spearman_p = pearson_r = pearson_p = kendall_tau = kendall_p = np.nan

        rows.append(
            {
                "Dimension": dim,
                "N": n,
                "SystemMean": round(float(np.mean(sys_arr)), 3),
                "HumanMean": round(float(np.mean(hum_arr)), 3),
                "Spearman_r": round(float(spearman_r), 4) if not np.isnan(spearman_r) else np.nan,
                "Spearman_p": round(float(spearman_p), 4) if not np.isnan(spearman_p) else np.nan,
                "Pearson_r": round(float(pearson_r), 4) if not np.isnan(pearson_r) else np.nan,
                "Pearson_p": round(float(pearson_p), 4) if not np.isnan(pearson_p) else np.nan,
                "Kendall_tau": round(float(kendall_tau), 4) if not np.isnan(kendall_tau) else np.nan,
                "Kendall_p": round(float(kendall_p), 4) if not np.isnan(kendall_p) else np.nan,
                "MSE": round(float(np.mean(diff ** 2)), 3),
                "Bias(Sys-Human)": round(float(np.mean(diff)), 3),
                "Within1": round(float(np.mean(np.abs(diff) <= 1.0)), 3),
            }
        )

    return rows


def summarize_overall(records: List[Dict], mode: str) -> Dict:
    sys_overall = []
    human_overall = []

    for rec in records:
        sys_scores = [rec.get(mode, {}).get(dim) for dim in DIMS]
        hum_scores = [rec.get("human", {}).get(dim) for dim in DIMS]
        if any(v is None for v in sys_scores) or any(v is None or v <= 0 for v in hum_scores):
            continue
        sys_overall.append(float(np.mean(sys_scores)))
        human_overall.append(float(np.mean(hum_scores)))

    n = len(sys_overall)
    if n == 0:
        return {"N": 0}

    sys_arr = np.array(sys_overall)
    hum_arr = np.array(human_overall)
    diff = sys_arr - hum_arr

    if n >= 3 and len(set(sys_overall)) > 1 and len(set(human_overall)) > 1:
        spearman_r, spearman_p = stats.spearmanr(sys_arr, hum_arr)
        pearson_r, pearson_p = stats.pearsonr(sys_arr, hum_arr)
        kendall_tau, kendall_p = stats.kendalltau(sys_arr, hum_arr)
    else:
        spearman_r = spearman_p = pearson_r = pearson_p = kendall_tau = kendall_p = np.nan

    median = np.median(sys_arr)
    high = sys_arr >= median
    low = sys_arr < median

    return {
        "N": n,
        "SystemMean": round(float(np.mean(sys_arr)), 3),
        "HumanMean": round(float(np.mean(hum_arr)), 3),
        "Spearman_r": round(float(spearman_r), 4) if not np.isnan(spearman_r) else np.nan,
        "Spearman_p": round(float(spearman_p), 4) if not np.isnan(spearman_p) else np.nan,
        "Pearson_r": round(float(pearson_r), 4) if not np.isnan(pearson_r) else np.nan,
        "Pearson_p": round(float(pearson_p), 4) if not np.isnan(pearson_p) else np.nan,
        "Kendall_tau": round(float(kendall_tau), 4) if not np.isnan(kendall_tau) else np.nan,
        "Kendall_p": round(float(kendall_p), 4) if not np.isnan(kendall_p) else np.nan,
        "MSE": round(float(np.mean(diff ** 2)), 3),
        "Bias(Sys-Human)": round(float(np.mean(diff)), 3),
        "Within1": round(float(np.mean(np.abs(diff) <= 1.0)), 3),
        "MedianSystem": round(float(median), 3),
        "HighGroupN": int(high.sum()),
        "LowGroupN": int(low.sum()),
        "HumanHighMean": round(float(hum_arr[high].mean()), 3) if high.any() else np.nan,
        "HumanLowMean": round(float(hum_arr[low].mean()), 3) if low.any() else np.nan,
        "HumanGapHighMinusLow": (
            round(float(hum_arr[high].mean() - hum_arr[low].mean()), 3)
            if high.any() and low.any()
            else np.nan
        ),
    }


def print_table(rows: List[Dict]):
    if not rows:
        print("(no rows)")
        return
    headers = [
        "Dimension",
        "N",
        "Spearman_r",
        "Pearson_r",
        "Kendall_tau",
        "MSE",
        "SystemMean",
        "HumanMean",
        "Bias(Sys-Human)",
        "Within1",
    ]
    print(" | ".join(f"{h:>15}" for h in headers))
    for row in rows:
        print(" | ".join(f"{str(row.get(h, '')):>15}" for h in headers))


def save_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    headers = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare rubrics scores with human quality scores.")
    parser.add_argument("--results-dir", default="results/rubrics_dual")
    parser.add_argument(
        "--mode",
        choices=["binary", "weighted7", "weighted10"],
        default="weighted7",
        help=(
            "binary: yes/no rubrics 1-7; "
            "weighted7: item scores are 0-10, final dimension score converted to 1-7; "
            "weighted10: intermediate weighted 0-10 score, not recommended for human comparison"
        ),
    )
    parser.add_argument("--save-csv", action="store_true")
    args = parser.parse_args()

    records = load_records(args.results_dir)
    print(f"Loaded XML files: {len(records)} from {args.results_dir}")
    print(f"Mode: {args.mode}")

    rows = summarize(records, args.mode)
    print("\nPer-dimension comparison")
    print_table(rows)

    overall = summarize_overall(records, args.mode)
    print("\nOverall comparison")
    for k, v in overall.items():
        print(f"{k}: {v}")

    if args.save_csv:
        out_path = os.path.join(args.results_dir, f"rubrics_analysis_{args.mode}.csv")
        save_csv(out_path, rows)
        print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
