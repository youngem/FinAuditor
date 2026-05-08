"""
Paper-ready team ranking analysis.

Main ranking table reports rank-alignment metrics only:
Spearman?, Pearson, Kendall Tau, and rank MSE. MAE is intentionally omitted
because it is redundant with MSE for rank-error reporting.
"""
import argparse
import os
import re
import numpy as np
from scipy import stats

SYSTEM_MODEL_NAME = "FinAuditor (DeepSeek V3)"
BASELINE_MODEL_NAME = "LLM-as-Judge (GPT-4.1)"

PAPER_DECISION_ACC = {'Bgreens': {'avg': 0.522, 'day': 0.469, 'month': 0.516, 'week': 0.581},
 'DKE': {'avg': 0.581, 'day': 0.596, 'month': 0.57, 'week': 0.577},
 'DataLovers': {'avg': 0.579, 'day': 0.597, 'month': 0.529, 'week': 0.611},
 'Finturbo': {'avg': 0.524, 'day': 0.504, 'month': 0.5, 'week': 0.568},
 'Jetsons': {'avg': 0.571, 'day': 0.607, 'month': 0.552, 'week': 0.555},
 'KrazyNLP': {'avg': 0.471, 'day': 0.514, 'month': 0.375, 'week': 0.525},
 'LangKG': {'avg': 0.518, 'day': 0.589, 'month': 0.424, 'week': 0.542},
 'PassionAI': {'avg': 0.537, 'day': 0.588, 'month': 0.466, 'week': 0.557},
 'SI4Fin': {'avg': 0.515, 'day': 0.525, 'month': 0.497, 'week': 0.524},
 'SigJBS': {'avg': 0.545, 'day': 0.609, 'month': 0.512, 'week': 0.513},
 'bds-LAB': {'avg': 0.462, 'day': 0.478, 'month': 0.474, 'week': 0.434},
 'iiserb': {'avg': 0.537, 'day': 0.576, 'month': 0.477, 'week': 0.558}}
PAPER_QUALITY = {'Bgreens': {'avg': 5.49,
             'clarity': 5.51,
             'logic': 5.61,
             'persuasiveness': 5.51,
             'readability': 5.09,
             'usefulness': 5.74},
 'DKE': {'avg': 5.74, 'clarity': 5.71, 'logic': 5.89, 'persuasiveness': 5.95, 'readability': 5.17, 'usefulness': 5.98},
 'DataLovers': {'avg': 5.5,
                'clarity': 5.56,
                'logic': 5.45,
                'persuasiveness': 5.32,
                'readability': 5.73,
                'usefulness': 5.47},
 'Finturbo': {'avg': 5.11,
              'clarity': 5.02,
              'logic': 5.39,
              'persuasiveness': 4.9,
              'readability': 4.86,
              'usefulness': 5.4},
 'Jetsons': {'avg': 5.9,
             'clarity': 6.0,
             'logic': 5.89,
             'persuasiveness': 5.81,
             'readability': 5.81,
             'usefulness': 6.01},
 'KrazyNLP': {'avg': 5.29,
              'clarity': 5.15,
              'logic': 5.49,
              'persuasiveness': 5.21,
              'readability': 5.01,
              'usefulness': 5.59},
 'LangKG': {'avg': 5.96,
            'clarity': 6.02,
            'logic': 5.92,
            'persuasiveness': 5.9,
            'readability': 5.81,
            'usefulness': 6.13},
 'PassionAI': {'avg': 4.7,
               'clarity': 4.64,
               'logic': 4.74,
               'persuasiveness': 4.39,
               'readability': 4.88,
               'usefulness': 4.86},
 'SI4Fin': {'avg': 5.56, 'clarity': 5.52, 'logic': 5.84, 'persuasiveness': 5.6, 'readability': 5.06, 'usefulness': 5.8},
 'SigJBS': {'avg': 5.67,
            'clarity': 5.76,
            'logic': 5.68,
            'persuasiveness': 5.59,
            'readability': 5.61,
            'usefulness': 5.72},
 'bds-LAB': {'avg': 4.99,
             'clarity': 4.91,
             'logic': 5.21,
             'persuasiveness': 5.03,
             'readability': 4.55,
             'usefulness': 5.27},
 'iiserb': {'avg': 5.19,
            'clarity': 5.01,
            'logic': 5.51,
            'persuasiveness': 5.14,
            'readability': 4.72,
            'usefulness': 5.57}}
PAPER_AUTO_EVAL = {'Bgreens': {'als': 4.575, 'wr': 0.615},
 'DKE': {'als': 4.803, 'wr': 0.783},
 'DataLovers': {'als': 4.134, 'wr': 0.345},
 'Finturbo': {'als': 4.625, 'wr': 0.169},
 'Jetsons': {'als': 4.834, 'wr': 0.762},
 'KrazyNLP': {'als': 4.83, 'wr': 0.962},
 'LangKG': {'als': 4.903, 'wr': 0.881},
 'PassionAI': {'als': 4.143, 'wr': 0.365},
 'SI4Fin': {'als': 4.916, 'wr': 0.956},
 'SigJBS': {'als': 4.597, 'wr': 0.526},
 'bds-LAB': {'als': 4.51, 'wr': 0.711},
 'iiserb': {'als': 4.807, 'wr': 0.93}}
TEAM_ID_MAP = {0: 'DKE',
 1: 'DataLovers',
 2: 'Finturbo',
 3: 'Jetsons',
 4: 'KrazyNLP',
 5: 'LangKG',
 6: 'PassionAI',
 7: 'Bgreens',
 8: 'SI4Fin',
 9: 'SigJBS',
 10: 'bds-LAB',
 11: 'iiserb'}

VERDICT_PATTERN = re.compile(r"<FinalVerdict>(.*?)</FinalVerdict>", re.IGNORECASE)
REC_PATTERN = re.compile(r"<Recommendation>(.*?)</Recommendation>", re.IGNORECASE)
GT_DAY = re.compile(r"<DayDecision>(.*?)</DayDecision>", re.IGNORECASE)
GT_WEEK = re.compile(r"<WeekDecision>(.*?)</WeekDecision>", re.IGNORECASE)
GT_MONTH = re.compile(r"<MonthDecision>(.*?)</MonthDecision>", re.IGNORECASE)
REPORT_ID_PATTERN = re.compile(r"<ReportID>(\d+)_(\d+)</ReportID>", re.IGNORECASE)
VERIFICATION_BLOCK = re.compile(r'<Verification\s+timeframe="(\w+)">(.*?)</Verification>', re.IGNORECASE | re.DOTALL)


def _safe_int(text):
    try:
        if text is None or str(text).strip().upper() == "N/A":
            return None
        return int(float(str(text).strip()))
    except Exception:
        return None


def parse_result_xml(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    report_id_match = REPORT_ID_PATTERN.search(content)
    if not report_id_match:
        return None

    team_id = int(report_id_match.group(1))
    doc_idx = int(report_id_match.group(2))

    gt = {
        "day": _safe_int(GT_DAY.search(content).group(1) if GT_DAY.search(content) else None),
        "week": _safe_int(GT_WEEK.search(content).group(1) if GT_WEEK.search(content) else None),
        "month": _safe_int(GT_MONTH.search(content).group(1) if GT_MONTH.search(content) else None),
    }

    verifications = {}
    for block_match in VERIFICATION_BLOCK.finditer(content):
        tf = block_match.group(1).lower()
        block = block_match.group(2)
        verdict_match = VERDICT_PATTERN.search(block)
        rec_match = REC_PATTERN.search(block)
        verifications[tf] = {
            "verdict": verdict_match.group(1).strip().upper() if verdict_match else "INCONCLUSIVE",
            "recommendation": rec_match.group(1).strip().upper() if rec_match else "HOLD",
        }

    return {
        "team_id": team_id,
        "doc_idx": doc_idx,
        "ground_truth": gt,
        "verifications": verifications,
    }


def verdict_to_decision(verdict, original_rec):
    rec_map = {"BUY": 1, "SELL": -1, "HOLD": 0}
    rec_val = rec_map.get(str(original_rec).upper(), 0)
    verdict = str(verdict).upper()
    if verdict == "SUPPORTED":
        return rec_val
    if verdict == "REFUTED":
        return -rec_val
    return 0


def load_all_results(results_dir):
    results = []
    if not os.path.exists(results_dir):
        print(f"Results directory not found: {results_dir}")
        return results
    for fname in os.listdir(results_dir):
        if fname.endswith(".xml"):
            parsed = parse_result_xml(os.path.join(results_dir, fname))
            if parsed:
                results.append(parsed)
    print(f"Loaded {len(results)} results from {results_dir}")
    return results


def compute_team_accuracy(results):
    team_stats = {}
    for r in results:
        tid = r["team_id"]
        team_stats.setdefault(tid, {"correct": 0, "total": 0, "by_tf": {}})
        for tf in ["day", "week", "month"]:
            if tf not in r["verifications"]:
                continue
            gt_val = r["ground_truth"].get(tf)
            if gt_val is None:
                continue
            v = r["verifications"][tf]
            pred = verdict_to_decision(v["verdict"], v["recommendation"])
            correct = int(pred == gt_val)
            team_stats[tid]["correct"] += correct
            team_stats[tid]["total"] += 1
            team_stats[tid]["by_tf"].setdefault(tf, {"correct": 0, "total": 0})
            team_stats[tid]["by_tf"][tf]["correct"] += correct
            team_stats[tid]["by_tf"][tf]["total"] += 1

    team_acc = {}
    for tid, s in team_stats.items():
        name = TEAM_ID_MAP.get(tid, f"Team_{tid}")
        row = {"avg": s["correct"] / s["total"] if s["total"] else 0.0,
               "total_samples": s["total"]}
        for tf in ["day", "week", "month"]:
            ts = s["by_tf"].get(tf, {"correct": 0, "total": 0})
            row[tf] = ts["correct"] / ts["total"] if ts["total"] else 0.0
        team_acc[name] = row
    return team_acc


def compute_ranking_metrics(system_scores, reference_scores):
    common = sorted(set(system_scores) & set(reference_scores))
    if len(common) < 2:
        return {"n_teams": len(common), "mse": None, "spearman": None, "pearson": None, "kendall": None}

    sys_vals = np.array([system_scores[t] for t in common], dtype=float)
    ref_vals = np.array([reference_scores[t] for t in common], dtype=float)

    sys_sorted = sorted(common, key=lambda t: system_scores[t], reverse=True)
    ref_sorted = sorted(common, key=lambda t: reference_scores[t], reverse=True)
    sys_rank = {t: i + 1 for i, t in enumerate(sys_sorted)}
    ref_rank = {t: i + 1 for i, t in enumerate(ref_sorted)}
    mse = float(np.mean([(sys_rank[t] - ref_rank[t]) ** 2 for t in common]))

    spearman, _ = stats.spearmanr(sys_vals, ref_vals)
    pearson, _ = stats.pearsonr(sys_vals, ref_vals)
    kendall, _ = stats.kendalltau(sys_vals, ref_vals)
    return {
        "n_teams": len(common),
        "spearman": float(spearman),
        "pearson": float(pearson),
        "kendall": float(kendall),
        "mse": mse,
        "sys_rank": sys_rank,
        "ref_rank": ref_rank,
    }


def print_metrics_table(rows):
    print("Model | N | Spearman? | Pearson | Kendall Tau | MSE")
    for name, m in rows:
        if m.get("mse") is None:
            print(f"{name} | {m.get('n_teams', 0)} | NA | NA | NA | NA")
        else:
            print(
                f"{name} | {m['n_teams']} | {m['spearman']:+.3f} | "
                f"{m['pearson']:+.3f} | {m['kendall']:+.3f} | {m['mse']:.2f}"
            )


def print_team_table(system_acc):
    print("Team | Original Paper Acc. | FinAuditor (DeepSeek V3) | LLM-as-Judge (GPT-4.1)")
    for team in sorted(PAPER_DECISION_ACC, key=lambda t: PAPER_DECISION_ACC[t]["avg"], reverse=True):
        print(
            f"{team} | {PAPER_DECISION_ACC[team]['avg']:.3f} | "
            f"{system_acc.get(team, {}).get('avg', 0.0):.3f} | "
            f"{PAPER_AUTO_EVAL.get(team, {}).get('als', 0.0):.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Paper-ready team ranking evaluation")
    parser.add_argument("--results-dir", type=str, default="results/fincritic_full")
    parser.add_argument("--csv-path", type=str, default="publicData.csv")
    args = parser.parse_args()

    results = load_all_results(args.results_dir)
    if not results:
        print("No results found. Run experiments first.")
        return

    system_acc = compute_team_accuracy(results)
    system_scores = {t: v["avg"] for t, v in system_acc.items()}
    reference_scores = {t: v["avg"] for t, v in PAPER_DECISION_ACC.items()}
    baseline_scores = {t: v["als"] for t, v in PAPER_AUTO_EVAL.items()}

    print_team_table(system_acc)
    print()
    print_metrics_table([
        (SYSTEM_MODEL_NAME, compute_ranking_metrics(system_scores, reference_scores)),
        (BASELINE_MODEL_NAME, compute_ranking_metrics(baseline_scores, reference_scores)),
    ])

    total_correct = sum(1 for r in results for tf in ["day", "week", "month"]
                        if tf in r["verifications"] and r["ground_truth"].get(tf) is not None
                        and verdict_to_decision(r["verifications"][tf]["verdict"],
                                                r["verifications"][tf]["recommendation"]) == r["ground_truth"][tf])
    total_samples = sum(1 for r in results for tf in ["day", "week", "month"]
                        if tf in r["verifications"] and r["ground_truth"].get(tf) is not None)
    if total_samples:
        print()
        print(f"Overall vs-human decision accuracy: {total_correct}/{total_samples} = {total_correct/total_samples:.3f}")


if __name__ == "__main__":
    main()
