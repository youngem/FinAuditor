
import os
import re
import glob
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from scipy import stats as scipy_stats

from config import SystemConfig, EXPERIMENTS, RUBRICS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



REPORT_ID_PATTERN = re.compile(r"<ReportID>(.*?)</ReportID>", re.IGNORECASE)
TICKER_PATTERN = re.compile(r"<Ticker>(.*?)</Ticker>", re.IGNORECASE)
VERIFICATION_PATTERN = re.compile(
    r'<Verification timeframe="([^"]+)">(.*?)</Verification>', re.DOTALL
)
RECOMMENDATION_PATTERN = re.compile(
    r"<Recommendation>(.*?)</Recommendation>", re.IGNORECASE
)
FINAL_VERDICT_PATTERN = re.compile(
    r"<FinalVerdict>(.*?)</FinalVerdict>", re.IGNORECASE
)

# Ground Truth 正则 (stock-price based labels)
GT_DAY_LABEL_PATTERN = re.compile(r"<DayLabel>(.*?)</DayLabel>", re.IGNORECASE)
GT_WEEK_LABEL_PATTERN = re.compile(r"<WeekLabel>(.*?)</WeekLabel>", re.IGNORECASE)
GT_MONTH_LABEL_PATTERN = re.compile(r"<MonthLabel>(.*?)</MonthLabel>", re.IGNORECASE)

# 人工 decision 正则 (用于辅助对比, 不作为主要 ground truth)
GT_DAY_DECISION_PATTERN = re.compile(r"<DayDecision>(.*?)</DayDecision>", re.IGNORECASE)
GT_WEEK_DECISION_PATTERN = re.compile(r"<WeekDecision>(.*?)</WeekDecision>", re.IGNORECASE)
GT_MONTH_DECISION_PATTERN = re.compile(r"<MonthDecision>(.*?)</MonthDecision>", re.IGNORECASE)

# Rubrics 评分正则
RUBRICS_SCORE_PATTERN = re.compile(
    r'<Dimension name="(\w+)" score="(\d+)">', re.IGNORECASE
)
WEIGHTED_RUBRICS_SCORE10_PATTERN = re.compile(
    r'<Dimension name="(\w+)"[^>]*score10="([\d.]+)"', re.IGNORECASE
)
WEIGHTED_RUBRICS_SCORE7_PATTERN = re.compile(
    r'<Dimension name="(\w+)"[^>]*score7_equivalent="([\d.]+)"', re.IGNORECASE
)
HUMAN_QUALITY_PATTERNS = {
    "Clarity": re.compile(r"<Clarity>([\d.]+)</Clarity>", re.IGNORECASE),
    "Logic": re.compile(r"<Logic>([\d.]+)</Logic>", re.IGNORECASE),
    "Persuasiveness": re.compile(r"<Persuasiveness>([\d.]+)</Persuasiveness>", re.IGNORECASE),
    "Readability": re.compile(r"<Readability>([\d.]+)</Readability>", re.IGNORECASE),
    "Usefulness": re.compile(r"<Usefulness>([\d.]+)</Usefulness>", re.IGNORECASE),
}




class XMLResultParser:
    @staticmethod
    def parse_file(filepath: str) -> Optional[Dict]:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            report_id_match = REPORT_ID_PATTERN.search(content)

            result = {
                "report_id": (
                    report_id_match.group(1).strip()
                    if report_id_match
                    else os.path.basename(filepath).replace(".xml", "")
                ),
                "verifications": {},
                "ground_truth_labels": {},
                "ground_truth_decisions": {},
                "rubrics_scores": {},
                "weighted_rubrics_scores10": {},
                "weighted_rubrics_scores7": {},
                "human_quality_scores": {},
            }

            # 解析验证结果
            for match in VERIFICATION_PATTERN.finditer(content):
                timeframe = match.group(1).strip()
                verification_content = match.group(2)
                rec_match = RECOMMENDATION_PATTERN.search(verification_content)
                verdict_match = FINAL_VERDICT_PATTERN.search(verification_content)

                result["verifications"][timeframe] = {
                    "recommendation": (
                        rec_match.group(1).strip().upper() if rec_match else "HOLD"
                    ),
                    "verdict": (
                        verdict_match.group(1).strip().upper()
                        if verdict_match
                        else "INCONCLUSIVE"
                    ),
                }

            # 解析 stock-price ground truth labels (真正的正确答案)
            day_label = GT_DAY_LABEL_PATTERN.search(content)
            week_label = GT_WEEK_LABEL_PATTERN.search(content)
            month_label = GT_MONTH_LABEL_PATTERN.search(content)

            result["ground_truth_labels"] = {
                "day_label": _safe_int(day_label.group(1) if day_label else 0),
                "week_label": _safe_int(week_label.group(1) if week_label else 0),
                "month_label": _safe_int(month_label.group(1) if month_label else 0),
            }

            # 解析人工 decision (辅助对比)
            day_dec = GT_DAY_DECISION_PATTERN.search(content)
            week_dec = GT_WEEK_DECISION_PATTERN.search(content)
            month_dec = GT_MONTH_DECISION_PATTERN.search(content)

            result["ground_truth_decisions"] = {
                "day_decision": _safe_int(day_dec.group(1) if day_dec else 0),
                "week_decision": _safe_int(week_dec.group(1) if week_dec else 0),
                "month_decision": _safe_int(month_dec.group(1) if month_dec else 0),
            }

            # 解析 Rubrics 自动评分
            for match in RUBRICS_SCORE_PATTERN.finditer(content):
                dim_name = match.group(1)
                dim_score = int(match.group(2))
                result["rubrics_scores"][dim_name] = dim_score

            # 解析 weighted rubrics 0-10 评分
            for match in WEIGHTED_RUBRICS_SCORE10_PATTERN.finditer(content):
                dim_name = match.group(1)
                dim_score = float(match.group(2))
                result["weighted_rubrics_scores10"][dim_name] = dim_score

            # 解析 weighted rubrics 最终 1-7 维度分，用于和人工分直接比较
            for match in WEIGHTED_RUBRICS_SCORE7_PATTERN.finditer(content):
                dim_name = match.group(1)
                dim_score = float(match.group(2))
                result["weighted_rubrics_scores7"][dim_name] = dim_score

            # 解析人工质量评分
            for dim_name, pattern in HUMAN_QUALITY_PATTERNS.items():
                match = pattern.search(content)
                if match:
                    result["human_quality_scores"][dim_name] = float(match.group(1))

            return result
        except Exception as e:
            logger.error(f"Failed to parse {filepath}: {e}")
            return None


def _safe_int(value) -> int:
    if value is None:
        return 0
    try:
        return int(float(value))
    except Exception:
        return 0




def load_ground_truth_from_csv(csv_path: str) -> Dict:
    try:
        import json
        df = pd.read_csv(csv_path)
        truth = {}

        # 先从 actual_labels.json 读取真实股价涨跌
        actual_labels = {}
        actual_labels_path = os.path.join(os.path.dirname(csv_path) or ".", "actual_labels.json")
        if os.path.exists(actual_labels_path):
            with open(actual_labels_path, "r", encoding="utf-8") as f:
                actual_labels = json.load(f)
            logger.info(f"Loaded actual stock price labels from {actual_labels_path}")
        else:
            logger.warning(f"actual_labels.json not found at {actual_labels_path}, falling back to CSV labels")

        for _, row in df.iterrows():
            doc_id = str(row.get("doc_id", "")).strip()
            if not doc_id:
                continue

            # 优先用 actual_labels.json 里从股价算出来的真实涨跌
            if doc_id in actual_labels:
                entry = actual_labels[doc_id]
                truth[doc_id] = {
                    "day_label": entry.get("actual_day_label", 0) or 0,
                    "week_label": entry.get("actual_week_label", 0) or 0,
                    "month_label": entry.get("actual_month_label", 0) or 0,
                    "day_decision": int(row.get("financial_decision_day", 0)),
                    "week_decision": int(row.get("financial_decision_week", 0)),
                    "month_decision": int(row.get("financial_decision_month", 0)),
                }
            else:
                truth[doc_id] = {
                    "day_label": int(row.get("day_label", 0)),
                    "week_label": int(row.get("week_label", 0)),
                    "month_label": int(row.get("month_label", 0)),
                    "day_decision": int(row.get("financial_decision_day", 0)),
                    "week_decision": int(row.get("financial_decision_week", 0)),
                    "month_decision": int(row.get("financial_decision_month", 0)),
                }
        return truth
    except Exception as e:
        logger.error(f"Failed to load ground truth: {e}")
        return {}


def calculate_accuracy(
    results: List[Dict],
    truth_map: Dict,
    timeframe: str,
    experiment_id: str,
) -> float:

    correct_count = 0
    valid_samples = 0

    gt_key = f"{timeframe.lower()}_label"

    for result in results:
        report_id = result["report_id"]
        verification = result["verifications"].get(timeframe, {})
        verdict = verification.get("verdict", "INCONCLUSIVE")
        recommendation = verification.get("recommendation", "HOLD")

        truth = truth_map.get(report_id, {})
        if not truth:
            truth = result.get("ground_truth_labels", {})
        actual = truth.get(gt_key, 0)

        # 跳过 INCONCLUSIVE
        if verdict == "INCONCLUSIVE":
            continue

        # 报告建议是否和实际一致
        analyst_right = False
        if recommendation == "BUY" and actual == 1:
            analyst_right = True
        elif recommendation == "SELL" and actual == -1:
            analyst_right = True
        elif recommendation == "HOLD" and actual == 0:
            analyst_right = True

        # 系统判断是否正确
        system_correct = False
        if analyst_right and verdict == "SUPPORTED":
            system_correct = True
        if (not analyst_right) and verdict == "REFUTED":
            system_correct = True

        if system_correct:
            correct_count += 1
        valid_samples += 1

    if valid_samples == 0:
        return np.nan

    return correct_count / valid_samples




def calculate_rubrics_correlation(results: List[Dict], score_key: str = "rubrics_scores") -> Dict:
    """
    计算系统 Rubrics 评分与人工 Likert 评分的 Pearson 和 Spearman 相关系数
    """
    dimensions = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]
    correlations = {}

    for dim in dimensions:
        system_scores = []
        human_scores = []

        for result in results:
            sys_score = result.get(score_key, {}).get(dim)
            human_score = result.get("human_quality_scores", {}).get(dim)

            if sys_score is not None and human_score is not None and human_score > 0:
                system_scores.append(sys_score)
                human_scores.append(human_score)

        if len(system_scores) >= 3:
            pearson_r, pearson_p = scipy_stats.pearsonr(system_scores, human_scores)
            spearman_r, spearman_p = scipy_stats.spearmanr(system_scores, human_scores)
            correlations[dim] = {
                "pearson_r": round(pearson_r, 4),
                "pearson_p": round(pearson_p, 4),
                "spearman_r": round(spearman_r, 4),
                "spearman_p": round(spearman_p, 4),
                "n_samples": len(system_scores),
            }
        else:
            correlations[dim] = {
                "pearson_r": np.nan,
                "pearson_p": np.nan,
                "spearman_r": np.nan,
                "spearman_p": np.nan,
                "n_samples": len(system_scores),
            }

    return correlations



def evaluate_experiment(
    experiment_id: str, results_root: str, truth_map: Dict
) -> Dict:
    """评估单个实验"""
    pattern = os.path.join(results_root, experiment_id, "*.xml")
    files = sorted(glob.glob(pattern))

    results = []
    for filepath in files:
        parsed = XMLResultParser.parse_file(filepath)
        if parsed:
            results.append(parsed)

    label = EXPERIMENTS.get(experiment_id, {}).get("label", experiment_id)

    if not results:
        return {
            "experiment": label,
            "Day_accuracy": np.nan,
            "Week_accuracy": np.nan,
            "Month_accuracy": np.nan,
        }

    metrics = {"experiment": label}

    # 计算准确率
    for tf in ["Day", "Week", "Month"]:
        acc = calculate_accuracy(results, truth_map, tf, experiment_id)
        metrics[f"{tf}_accuracy"] = acc

    # 如果是 full system, 额外计算 rubrics 相关系数
    if experiment_id == "fincritic_full":
        correlations = calculate_rubrics_correlation(results)
        metrics["rubrics_correlations"] = correlations
        weighted_correlations = calculate_rubrics_correlation(
            results, score_key="weighted_rubrics_scores7"
        )
        metrics["weighted_rubrics_correlations"] = weighted_correlations

    return metrics


def main():
    results_root = SystemConfig.RESULTS_PATH
    csv_path = SystemConfig.CSV_PATH
    truth_map = load_ground_truth_from_csv(csv_path)

    all_metrics = []
    rubrics_corr = None
    weighted_rubrics_corr = None

    for exp_id in EXPERIMENTS.keys():
        metrics = evaluate_experiment(exp_id, results_root, truth_map)
        if "rubrics_correlations" in metrics:
            rubrics_corr = metrics.pop("rubrics_correlations")
        if "weighted_rubrics_correlations" in metrics:
            weighted_rubrics_corr = metrics.pop("weighted_rubrics_correlations")
        all_metrics.append(metrics)

    if not all_metrics:
        print("No results found.")
        return

    #  准确率表
    df = pd.DataFrame(all_metrics)
    target_cols = ["experiment", "Day_accuracy", "Week_accuracy", "Month_accuracy"]
    final_cols = [c for c in target_cols if c in df.columns]
    df = df[final_cols]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    pd.set_option("display.float_format", "{:.1%}".format)

    print("\n" + "=" * 70)
    print("DECISION ACCURACY (Ground Truth = Actual Stock Price Movement)")
    print("=" * 70)
    print(df.to_string(index=False))

    output_path = os.path.join(
        os.path.dirname(results_root), "final_ablation_results.csv"
    )
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")

    # Rubrics 相关系数表
    if rubrics_corr:
        print("\n" + "=" * 70)
        print("RUBRICS CORRELATION (System Scores vs Human Likert Scores)")
        print("=" * 70)
        corr_rows = []
        for dim, corr in rubrics_corr.items():
            corr_rows.append(
                {
                    "Dimension": dim,
                    "Pearson_r": corr["pearson_r"],
                    "Pearson_p": corr["pearson_p"],
                    "Spearman_r": corr["spearman_r"],
                    "Spearman_p": corr["spearman_p"],
                    "N": corr["n_samples"],
                }
            )

        corr_df = pd.DataFrame(corr_rows)
        pd.set_option("display.float_format", "{:.4f}".format)
        print(corr_df.to_string(index=False))

        corr_output = os.path.join(
            os.path.dirname(results_root), "rubrics_correlation_results.csv"
        )
        corr_df.to_csv(corr_output, index=False)
        print(f"\nSaved to: {corr_output}")

    if weighted_rubrics_corr:
        print("\n" + "=" * 70)
        print("WEIGHTED RUBRICS CORRELATION (final 1-7 Scores vs Human Likert Scores)")
        print("=" * 70)
        corr_rows = []
        for dim, corr in weighted_rubrics_corr.items():
            corr_rows.append(
                {
                    "Dimension": dim,
                    "Pearson_r": corr["pearson_r"],
                    "Pearson_p": corr["pearson_p"],
                    "Spearman_r": corr["spearman_r"],
                    "Spearman_p": corr["spearman_p"],
                    "N": corr["n_samples"],
                }
            )

        corr_df = pd.DataFrame(corr_rows)
        pd.set_option("display.float_format", "{:.4f}".format)
        print(corr_df.to_string(index=False))

        corr_output = os.path.join(
            os.path.dirname(results_root), "weighted_rubrics_correlation_results.csv"
        )
        corr_df.to_csv(corr_output, index=False)
        print(f"\nSaved to: {corr_output}")

    full_path = os.path.join(results_root, "fincritic_full")
    no_table_path = os.path.join(results_root, "ablation_no_tables")
    if os.path.exists(full_path) and os.path.exists(no_table_path):
        print("\n" + "=" * 70)
        print("TABLE ABLATION COMPARISON")
        print("=" * 70)
        full_metrics = evaluate_experiment("fincritic_full", results_root, truth_map)
        no_table_metrics = evaluate_experiment("ablation_no_tables", results_root, truth_map)
        comparison_rows = []
        for tf in ["Day", "Week", "Month"]:
            comparison_rows.append(
                {
                    "Timeframe": tf,
                    "With_Tables": full_metrics.get(f"{tf}_accuracy", np.nan),
                    "Without_Tables": no_table_metrics.get(f"{tf}_accuracy", np.nan),
                }
            )
        comp_df = pd.DataFrame(comparison_rows)
        pd.set_option("display.float_format", "{:.1%}".format)
        print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
