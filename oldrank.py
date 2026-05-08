"""
team_ranking_eval.py
Earnings2Insights Team Ranking Evaluation
"""

import os
import re
import json
import argparse
import numpy as np
import pandas as pd
from scipy import stats

# Table 1: Financial Decision Accuracy (vs actual stock)
PAPER_DECISION_ACC = {
    "DKE":        {"avg": 0.581, "day": 0.596, "week": 0.577, "month": 0.570},
    "DataLovers": {"avg": 0.579, "day": 0.597, "week": 0.611, "month": 0.529},
    "Jetsons":    {"avg": 0.571, "day": 0.607, "week": 0.555, "month": 0.552},
    "SigJBS":     {"avg": 0.545, "day": 0.609, "week": 0.513, "month": 0.512},
    "iiserb":     {"avg": 0.537, "day": 0.576, "week": 0.558, "month": 0.477},
    "PassionAI":  {"avg": 0.537, "day": 0.588, "week": 0.557, "month": 0.466},
    "Finturbo":   {"avg": 0.524, "day": 0.504, "week": 0.568, "month": 0.500},
    "Bgreens":    {"avg": 0.522, "day": 0.469, "week": 0.581, "month": 0.516},
    "LangKG":     {"avg": 0.518, "day": 0.589, "week": 0.542, "month": 0.424},
    "SI4Fin":     {"avg": 0.515, "day": 0.525, "week": 0.524, "month": 0.497},
    "KrazyNLP":   {"avg": 0.471, "day": 0.514, "week": 0.525, "month": 0.375},
    "bds-LAB":    {"avg": 0.462, "day": 0.478, "week": 0.434, "month": 0.474},
}

# Table 2: Human Quality Scores
PAPER_QUALITY = {
    "LangKG":     {"avg": 5.96, "clarity": 6.02, "logic": 5.92, "persuasiveness": 5.90, "readability": 5.81, "usefulness": 6.13},
    "Jetsons":    {"avg": 5.90, "clarity": 6.00, "logic": 5.89, "persuasiveness": 5.81, "readability": 5.81, "usefulness": 6.01},
    "DKE":        {"avg": 5.74, "clarity": 5.71, "logic": 5.89, "persuasiveness": 5.95, "readability": 5.17, "usefulness": 5.98},
    "SigJBS":     {"avg": 5.67, "clarity": 5.76, "logic": 5.68, "persuasiveness": 5.59, "readability": 5.61, "usefulness": 5.72},
    "SI4Fin":     {"avg": 5.56, "clarity": 5.52, "logic": 5.84, "persuasiveness": 5.60, "readability": 5.06, "usefulness": 5.80},
    "DataLovers": {"avg": 5.50, "clarity": 5.56, "logic": 5.45, "persuasiveness": 5.32, "readability": 5.73, "usefulness": 5.47},
    "Bgreens":    {"avg": 5.49, "clarity": 5.51, "logic": 5.61, "persuasiveness": 5.51, "readability": 5.09, "usefulness": 5.74},
    "KrazyNLP":   {"avg": 5.29, "clarity": 5.15, "logic": 5.49, "persuasiveness": 5.21, "readability": 5.01, "usefulness": 5.59},
    "iiserb":     {"avg": 5.19, "clarity": 5.01, "logic": 5.51, "persuasiveness": 5.14, "readability": 4.72, "usefulness": 5.57},
    "Finturbo":   {"avg": 5.11, "clarity": 5.02, "logic": 5.39, "persuasiveness": 4.90, "readability": 4.86, "usefulness": 5.40},
    "bds-LAB":    {"avg": 4.99, "clarity": 4.91, "logic": 5.21, "persuasiveness": 5.03, "readability": 4.55, "usefulness": 5.27},
    "PassionAI":  {"avg": 4.70, "clarity": 4.64, "logic": 4.74, "persuasiveness": 4.39, "readability": 4.88, "usefulness": 4.86},
}

# Table 3: Paper's Automatic Evaluation (ALS = Average Likert Score by their machine)
PAPER_AUTO_EVAL = {
    "SI4Fin":     {"als": 4.916, "wr": 0.956},
    "LangKG":     {"als": 4.903, "wr": 0.881},
    "Jetsons":    {"als": 4.834, "wr": 0.762},
    "KrazyNLP":   {"als": 4.830, "wr": 0.962},
    "iiserb":     {"als": 4.807, "wr": 0.930},
    "DKE":        {"als": 4.803, "wr": 0.783},
    "Finturbo":   {"als": 4.625, "wr": 0.169},
    "SigJBS":     {"als": 4.597, "wr": 0.526},
    "Bgreens":    {"als": 4.575, "wr": 0.615},
    "bds-LAB":    {"als": 4.510, "wr": 0.711},
    "PassionAI":  {"als": 4.143, "wr": 0.365},
    "DataLovers": {"als": 4.134, "wr": 0.345},
}

# team_id → team_name 映射
TEAM_ID_MAP = {
    0:  "DKE",
    1:  "DataLovers",
    2:  "Finturbo",
    3:  "Jetsons",
    4:  "KrazyNLP",
    5:  "LangKG",
    6:  "PassionAI",
    7:  "Bgreens",
    8:  "SI4Fin",
    9:  "SigJBS",
    10: "bds-LAB",
    11: "iiserb",
}

VERDICT_PATTERN = re.compile(r"<FinalVerdict>(.*?)</FinalVerdict>", re.IGNORECASE)
TIMEFRAME_PATTERN = re.compile(r'<Verification\s+timeframe="(\w+)">', re.IGNORECASE)
REC_PATTERN = re.compile(r"<Recommendation>(.*?)</Recommendation>", re.IGNORECASE)
GT_DAY = re.compile(r"<DayDecision>(.*?)</DayDecision>", re.IGNORECASE)
GT_WEEK = re.compile(r"<WeekDecision>(.*?)</WeekDecision>", re.IGNORECASE)
GT_MONTH = re.compile(r"<MonthDecision>(.*?)</MonthDecision>", re.IGNORECASE)
TEAM_ID_PATTERN = re.compile(r"<ReportID>(\d+)_(\d+)</ReportID>", re.IGNORECASE)


def parse_result_xml(filepath):
    """解析单个实验结果 XML 文件"""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    report_id_match = TEAM_ID_PATTERN.search(content)
    if not report_id_match:
        return None

    team_id = int(report_id_match.group(1))
    doc_idx = int(report_id_match.group(2))

    gt_day = GT_DAY.search(content)
    gt_week = GT_WEEK.search(content)
    gt_month = GT_MONTH.search(content)

    gt = {
        "day": int(gt_day.group(1)) if gt_day and gt_day.group(1) != "N/A" else None,
        "week": int(gt_week.group(1)) if gt_week and gt_week.group(1) != "N/A" else None,
        "month": int(gt_month.group(1)) if gt_month and gt_month.group(1) != "N/A" else None,
    }

    verifications = {}
    blocks = re.split(r'(<Verification\s+timeframe=")', content)

    for i in range(1, len(blocks), 2):
        block = blocks[i] + blocks[i + 1] if i + 1 < len(blocks) else blocks[i]
        tf_match = TIMEFRAME_PATTERN.search("<Verification " + block)
        if not tf_match:
            continue
        tf = tf_match.group(1).lower()

        verdict_match = VERDICT_PATTERN.search(block)
        rec_match = REC_PATTERN.search(block)

        verdict = verdict_match.group(1).strip().upper() if verdict_match else "INCONCLUSIVE"
        rec = rec_match.group(1).strip().upper() if rec_match else "HOLD"

        verifications[tf] = {"verdict": verdict, "recommendation": rec}

    return {
        "team_id": team_id,
        "doc_idx": doc_idx,
        "ground_truth": gt,
        "verifications": verifications,
    }


def verdict_to_decision(verdict, original_rec):
    """SUPPORTED → 信任原始推荐, REFUTED → 反转, INCONCLUSIVE → HOLD"""
    rec_map = {"BUY": 1, "SELL": -1, "HOLD": 0}
    rec_val = rec_map.get(original_rec, 0)

    if verdict == "SUPPORTED":
        return rec_val
    elif verdict == "REFUTED":
        return -rec_val
    else:
        return 0


def load_all_results(results_dir):
    """加载指定实验目录下所有 XML 结果"""
    results = []
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return results

    for fname in os.listdir(results_dir):
        if not fname.endswith(".xml"):
            continue
        fpath = os.path.join(results_dir, fname)
        parsed = parse_result_xml(fpath)
        if parsed:
            results.append(parsed)

    print(f"Loaded {len(results)} results from {results_dir}")
    return results


def compute_team_accuracy(results, comparison="human"):
    """计算每个 team 的 decision accuracy"""
    team_stats = {}

    for r in results:
        tid = r["team_id"]
        if tid not in team_stats:
            team_stats[tid] = {"correct": 0, "total": 0, "by_tf": {}}

        for tf in ["day", "week", "month"]:
            if tf not in r["verifications"]:
                continue

            v = r["verifications"][tf]
            gt_val = r["ground_truth"].get(tf)
            if gt_val is None:
                continue

            system_decision = verdict_to_decision(v["verdict"], v["recommendation"])
            correct = (system_decision == gt_val)

            team_stats[tid]["correct"] += int(correct)
            team_stats[tid]["total"] += 1

            if tf not in team_stats[tid]["by_tf"]:
                team_stats[tid]["by_tf"][tf] = {"correct": 0, "total": 0}
            team_stats[tid]["by_tf"][tf]["correct"] += int(correct)
            team_stats[tid]["by_tf"][tf]["total"] += 1

    team_acc = {}
    for tid, s in team_stats.items():
        team_name = TEAM_ID_MAP.get(tid, f"Team_{tid}")
        acc = s["correct"] / s["total"] if s["total"] > 0 else 0

        tf_acc = {}
        for tf in ["day", "week", "month"]:
            if tf in s["by_tf"]:
                ts = s["by_tf"][tf]
                tf_acc[tf] = ts["correct"] / ts["total"] if ts["total"] > 0 else 0
            else:
                tf_acc[tf] = 0

        team_acc[team_name] = {
            "avg": acc,
            "day": tf_acc["day"],
            "week": tf_acc["week"],
            "month": tf_acc["month"],
            "total_samples": s["total"],
        }

    return team_acc


def compute_ranking_metrics(system_scores, paper_scores):
    """
    计算两个排名的对齐程度，返回 MAE/MSE + 三种相关系数。

    system_scores, paper_scores: dict {team_name: numeric_score}
        分数高 = 排名靠前
    返回 dict 包含:
        n_teams, mae, mse,
        spearman_rho / spearman_p   —— 基于排名的相关性
        kendall_tau  / kendall_p    —— 基于成对一致性的相关性，小样本更稳
        pearson_r    / pearson_p    —— 基于原始数值的线性相关
        sys_ranks, paper_ranks      —— 用于打印对比表
    """
    common_teams = sorted(set(system_scores.keys()) & set(paper_scores.keys()))
    if len(common_teams) < 2:
        return {
            "n_teams": len(common_teams),
            "mae": None, "mse": None,
            "spearman_rho": None, "spearman_p": None,
            "kendall_tau": None,  "kendall_p": None,
            "pearson_r": None,    "pearson_p": None,
            "sys_ranks": {}, "paper_ranks": {},
        }

    # 原始数值（Pearson 用）
    sys_vals   = np.array([system_scores[t] for t in common_teams], dtype=float)
    paper_vals = np.array([paper_scores[t] for t in common_teams], dtype=float)

    # 排名（高分 = rank 1），用于 MAE/MSE 和打印
    sys_sorted = sorted(common_teams, key=lambda t: system_scores[t], reverse=True)
    paper_sorted = sorted(common_teams, key=lambda t: paper_scores[t], reverse=True)
    sys_ranks   = {t: i + 1 for i, t in enumerate(sys_sorted)}
    paper_ranks = {t: i + 1 for i, t in enumerate(paper_sorted)}

    diffs    = [abs(sys_ranks[t] - paper_ranks[t]) for t in common_teams]
    sq_diffs = [(sys_ranks[t] - paper_ranks[t]) ** 2 for t in common_teams]
    mae = float(np.mean(diffs))
    mse = float(np.mean(sq_diffs))

    # 三种相关系数（scipy 内部会自动处理）
    spearman_rho, spearman_p = stats.spearmanr(sys_vals, paper_vals)
    kendall_tau,  kendall_p  = stats.kendalltau(sys_vals, paper_vals)
    pearson_r,    pearson_p  = stats.pearsonr(sys_vals, paper_vals)

    return {
        "n_teams":      len(common_teams),
        "mae":          mae,
        "mse":          mse,
        "spearman_rho": float(spearman_rho),
        "spearman_p":   float(spearman_p),
        "kendall_tau":  float(kendall_tau),
        "kendall_p":    float(kendall_p),
        "pearson_r":    float(pearson_r),
        "pearson_p":    float(pearson_p),
        "sys_ranks":    sys_ranks,
        "paper_ranks":  paper_ranks,
    }


def significance_marker(p):

    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""  # 不显著


def print_metrics(title, m):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)
    if m["mae"] is None:
        print("  (Insufficient overlap between rankings — cannot compute.)")
        return

    print(f"  Teams compared:    {m['n_teams']}")
    print(f"  MAE  (rank):       {m['mae']:.2f}")
    print(f"  MSE  (rank):       {m['mse']:.2f}")
    print(f"  Spearman  rho:     {m['spearman_rho']:+.3f}  "
          f"(p={m['spearman_p']:.4f}) {significance_marker(m['spearman_p'])}")
    print(f"  Kendall   tau:     {m['kendall_tau']:+.3f}  "
          f"(p={m['kendall_p']:.4f}) {significance_marker(m['kendall_p'])}")
    print(f"  Pearson   r:       {m['pearson_r']:+.3f}  "
          f"(p={m['pearson_p']:.4f}) {significance_marker(m['pearson_p'])}")
    print(f"  (Significance: * p<.05, ** p<.01, *** p<.001)")


def print_comparison_table(system_acc, paper_acc, paper_auto):

    print("\n" + "=" * 100)
    print("TEAM RANKING COMPARISON")
    print("=" * 100)

    teams_sorted = sorted(paper_acc.keys(), key=lambda t: paper_acc[t]["avg"], reverse=True)

    print(f"\n{'Team':<12} | {'Paper(Human)':<14} | {'System(Ours)':<14} | {'Paper(Auto)':<14} | {'Rank Δ'}")
    print("-" * 80)

    paper_sorted = sorted(paper_acc.keys(), key=lambda t: paper_acc[t]["avg"], reverse=True)
    system_sorted = sorted(
        [t for t in system_acc.keys() if t in paper_acc],
        key=lambda t: system_acc[t]["avg"],
        reverse=True,
    )

    paper_ranks = {t: i + 1 for i, t in enumerate(paper_sorted)}
    system_ranks = {t: i + 1 for i, t in enumerate(system_sorted)}

    for team in teams_sorted:
        p_acc = paper_acc[team]["avg"]
        s_acc = system_acc.get(team, {}).get("avg", 0)
        a_acc = paper_auto.get(team, {}).get("als", 0)

        p_rank = paper_ranks.get(team, "?")
        s_rank = system_ranks.get(team, "?")
        delta = f"{s_rank - p_rank:+d}" if isinstance(s_rank, int) and isinstance(p_rank, int) else "?"

        print(f"{team:<12} | #{p_rank:<2} {p_acc:.3f}      | #{s_rank:<2} {s_acc:.3f}      | {a_acc:.3f}         | {delta}")


def main():
    parser = argparse.ArgumentParser(description="Team Ranking Evaluation")
    parser.add_argument("--results-dir", type=str, default="results/fincritic_full")
    parser.add_argument("--csv-path", type=str, default="publicData.csv")
    args = parser.parse_args()

    results = load_all_results(args.results_dir)
    if not results:
        print("No results found. Run experiments first.")
        return

    system_acc = compute_team_accuracy(results, comparison="human")

    paper_human_acc = {t: v["avg"] for t, v in PAPER_DECISION_ACC.items()}
    paper_auto_acc  = {t: v["als"] for t, v in PAPER_AUTO_EVAL.items()}

    # 对比表
    print_comparison_table(system_acc, PAPER_DECISION_ACC, PAPER_AUTO_EVAL)

    # 我们的系统 vs human
    system_avg_acc = {t: v["avg"] for t, v in system_acc.items()}
    metrics_vs_human = compute_ranking_metrics(system_avg_acc, paper_human_acc)
    print_metrics("RANKING METRICS: Our System vs Human Ranking", metrics_vs_human)

    # Paper 的 baseline vs human
    metrics_paper_auto = compute_ranking_metrics(paper_auto_acc, paper_human_acc)
    print_metrics("RANKING METRICS: Paper's Auto Eval vs Human (Baseline)", metrics_paper_auto)

    # Per-timeframe accuracy
    print("\n" + "=" * 60)
    print("PER-TIMEFRAME ACCURACY")
    print("=" * 60)
    for tf in ["day", "week", "month"]:
        print(f"\n--- {tf.upper()} ---")
        print(f"{'Team':<12} | {'Paper(Human)':<14} | {'System(Ours)':<14}")
        print("-" * 50)
        for team in sorted(PAPER_DECISION_ACC.keys(),
                           key=lambda t: PAPER_DECISION_ACC[t][tf], reverse=True):
            p = PAPER_DECISION_ACC[team][tf]
            s = system_acc.get(team, {}).get(tf, 0)
            print(f"{team:<12} | {p:.3f}          | {s:.3f}")

    # 总体 accuracy
    total_correct = sum(1 for r in results
                        for tf in ["day", "week", "month"]
                        if tf in r["verifications"]
                        and r["ground_truth"].get(tf) is not None
                        and verdict_to_decision(
                            r["verifications"][tf]["verdict"],
                            r["verifications"][tf]["recommendation"]
                        ) == r["ground_truth"][tf])
    total_samples = sum(1 for r in results
                        for tf in ["day", "week", "month"]
                        if tf in r["verifications"]
                        and r["ground_truth"].get(tf) is not None)

    print(f"\n{'=' * 60}")
    print(f"OVERALL SYSTEM ACCURACY: {total_correct}/{total_samples} = {total_correct/total_samples:.3f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()