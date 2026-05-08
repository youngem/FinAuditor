"""
Generate a clean ablation table for paper Table 4.

Rows are teams plus an Overall row. Columns are experiment-level vs-human
decision accuracy and coverage. We intentionally do not report vs-actual-stock
accuracy or custom QF-gap style metrics in this table.
"""
import argparse
import os
import re
from typing import Dict, List

import pandas as pd

from config import EXPERIMENTS, SystemConfig
from oldrank import TEAM_ID_MAP, parse_result_xml, verdict_to_decision


DEFAULT_EXPERIMENTS = [
    "fincritic_full",
    "ablation_zeroshot",
    "ablation_wo_ws",
    "ablation_wo_ss",
    "ablation_wo_react",
    "ablation_wo_ci",
    "ablation_wo_all_tools",
]


def team_id_from_doc_id(doc_id: str):
    m = re.match(r"(\d+)_", str(doc_id))
    return int(m.group(1)) if m else None


def expected_counts_by_team(csv_path: str) -> Dict[int, int]:
    """Expected decision count per team = number of reports * 3 horizons."""
    df = pd.read_csv(csv_path)
    counts = {}
    for doc_id in df["doc_id"].astype(str):
        tid = team_id_from_doc_id(doc_id)
        if tid is not None:
            counts[tid] = counts.get(tid, 0) + 3
    return counts


def load_experiment_results(results_root: str, experiment: str) -> List[dict]:
    exp_dir = os.path.join(results_root, experiment)
    if not os.path.exists(exp_dir):
        return []
    records = []
    for fname in os.listdir(exp_dir):
        if not fname.endswith(".xml"):
            continue
        parsed = parse_result_xml(os.path.join(exp_dir, fname))
        if parsed:
            records.append(parsed)
    return records


def compute_vs_human_by_team(records: List[dict], expected_counts: Dict[int, int]) -> Dict[str, dict]:
    stats = {}
    for r in records:
        tid = r["team_id"]
        stats.setdefault(tid, {"correct": 0, "total": 0})
        for tf in ["day", "week", "month"]:
            if tf not in r["verifications"]:
                continue
            gt_val = r["ground_truth"].get(tf)
            if gt_val is None:
                continue
            v = r["verifications"][tf]
            pred = verdict_to_decision(v["verdict"], v["recommendation"])
            stats[tid]["correct"] += int(pred == gt_val)
            stats[tid]["total"] += 1

    rows = {}
    total_correct = 0
    total_seen = 0
    total_expected = 0
    for tid in sorted(expected_counts):
        team = TEAM_ID_MAP.get(tid, f"Team_{tid}")
        s = stats.get(tid, {"correct": 0, "total": 0})
        expected = expected_counts.get(tid, 0)
        acc = s["correct"] / s["total"] if s["total"] else None
        coverage = s["total"] / expected if expected else None
        rows[team] = {"accuracy": acc, "coverage": coverage, "n": s["total"]}
        total_correct += s["correct"]
        total_seen += s["total"]
        total_expected += expected

    rows["Overall"] = {
        "accuracy": total_correct / total_seen if total_seen else None,
        "coverage": total_seen / total_expected if total_expected else None,
        "n": total_seen,
    }
    return rows


def fmt(x):
    return "" if x is None else f"{x:.3f}"


def build_table(results_root: str, csv_path: str, experiments: List[str]) -> pd.DataFrame:
    expected = expected_counts_by_team(csv_path)
    team_names = [TEAM_ID_MAP.get(tid, f"Team_{tid}") for tid in sorted(expected)] + ["Overall"]
    table = pd.DataFrame({"Team": team_names})

    for exp in experiments:
        records = load_experiment_results(results_root, exp)
        by_team = compute_vs_human_by_team(records, expected)
        label = EXPERIMENTS.get(exp, {}).get("label", exp)
        table[f"{label} Acc. vs Human"] = [fmt(by_team.get(team, {}).get("accuracy")) for team in team_names]
        table[f"{label} Coverage"] = [fmt(by_team.get(team, {}).get("coverage")) for team in team_names]

    return table


def main():
    parser = argparse.ArgumentParser(description="Generate team-level ablation table.")
    parser.add_argument("--results-root", default=SystemConfig.RESULTS_PATH)
    parser.add_argument("--csv-path", default=SystemConfig.CSV_PATH)
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=DEFAULT_EXPERIMENTS,
        help="Experiment ids to include.",
    )
    parser.add_argument("--output", default="team_ablation_table.csv")
    args = parser.parse_args()

    table = build_table(args.results_root, args.csv_path, args.experiments)
    print(table.to_string(index=False))
    out_path = os.path.join(args.results_root, args.output)
    table.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
