

import os
import re
import glob
import logging
import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VERIFICATION_PATTERN = re.compile(
    r'<Verification timeframe="([^"]+)">(.*?)</Verification>', re.DOTALL
)
RECOMMENDATION_PATTERN = re.compile(r"<Recommendation>(.*?)</Recommendation>", re.IGNORECASE)
FINAL_VERDICT_PATTERN = re.compile(r"<FinalVerdict>(.*?)</FinalVerdict>", re.IGNORECASE)
ANCHOR_DATE_PATTERN = re.compile(r"<AnchorDate>(.*?)</AnchorDate>", re.IGNORECASE)
EARNINGS_DATE_PATTERN = re.compile(r"<EarningsDate>(.*?)</EarningsDate>", re.IGNORECASE)
ROUNDS_PATTERN = re.compile(r"<Rounds>(\d+)</Rounds>", re.IGNORECASE)
REPORT_ID_PATTERN = re.compile(r"<ReportID>(.*?)</ReportID>", re.IGNORECASE)
TICKER_PATTERN = re.compile(r"<Ticker>(.*?)</Ticker>", re.IGNORECASE)
EXPERIMENT_ID_PATTERN = re.compile(r"<ID>(.*?)</ID>", re.IGNORECASE)

# Ground truth patterns
GT_DAY_LABEL = re.compile(r"<DayLabel>(.*?)</DayLabel>", re.IGNORECASE)
GT_WEEK_LABEL = re.compile(r"<WeekLabel>(.*?)</WeekLabel>", re.IGNORECASE)
GT_MONTH_LABEL = re.compile(r"<MonthLabel>(.*?)</MonthLabel>", re.IGNORECASE)

# Step-level patterns
STEP_PATTERN = re.compile(r'<Step round="(\d+)">(.*?)</Step>', re.DOTALL)
THINK_PATTERN = re.compile(r"<Think><!\[CDATA\[(.*?)\]\]></Think>", re.DOTALL)
TOOL_CALL_PATTERN = re.compile(r'<ToolCall name="([^"]+)">(.*?)</ToolCall>', re.DOTALL)
TOOL_RESULT_PATTERN = re.compile(r"<ToolResult><!\[CDATA\[(.*?)\]\]></ToolResult>", re.DOTALL)
CODE_PATTERN = re.compile(r"<Code><!\[CDATA\[(.*?)\]\]></Code>", re.DOTALL)
CODE_RESULT_PATTERN = re.compile(r"<CodeResult><!\[CDATA\[(.*?)\]\]></CodeResult>", re.DOTALL)
ANSWER_PATTERN = re.compile(r"<Answer>(.*?)</Answer>", re.DOTALL)
VERDICT_IN_ANSWER = re.compile(r"<verdict>(.*?)</verdict>", re.IGNORECASE)
NO_ACTION_PATTERN = re.compile(r"<NoAction/>")
SEMANTIC_SEARCH_COUNT = re.compile(r"<SemanticSearch>(\d+)</SemanticSearch>")
PYTHON_COUNT = re.compile(r"<PythonInterpreter>(\d+)</PythonInterpreter>")
WEB_SEARCH_COUNT = re.compile(r"<WebSearch>(\d+)</WebSearch>")

# Tool usage patterns
TOOL_DISABLED_PATTERN = re.compile(r"Tools disabled", re.IGNORECASE)
CODE_NOT_AVAILABLE = re.compile(r"Code interpreter not available", re.IGNORECASE)
CODE_ERROR_PATTERN = re.compile(r"Error:|SyntaxError:|TypeError:|KeyError:|SECURITY:", re.IGNORECASE)


def parse_verification_block(block_text: str, timeframe: str) -> Dict:
    """Parse a single <Verification> block into structured data."""
    result = {
        "timeframe": timeframe,
        "recommendation": "",
        "final_verdict": "",
        "anchor_date": "",
        "rounds": 0,
        "steps": [],
        "tool_usage": {"semantic_search": 0, "python": 0, "web_search": 0},
        "errors_detected": [],
    }

    # Basic fields
    m = RECOMMENDATION_PATTERN.search(block_text)
    if m:
        result["recommendation"] = m.group(1).strip()
    m = FINAL_VERDICT_PATTERN.search(block_text)
    if m:
        result["final_verdict"] = m.group(1).strip()
    m = ANCHOR_DATE_PATTERN.search(block_text)
    if m:
        result["anchor_date"] = m.group(1).strip()
    m = ROUNDS_PATTERN.search(block_text)
    if m:
        result["rounds"] = int(m.group(1))

    # Tool usage counts
    m = SEMANTIC_SEARCH_COUNT.search(block_text)
    if m:
        result["tool_usage"]["semantic_search"] = int(m.group(1))
    m = PYTHON_COUNT.search(block_text)
    if m:
        result["tool_usage"]["python"] = int(m.group(1))
    m = WEB_SEARCH_COUNT.search(block_text)
    if m:
        result["tool_usage"]["web_search"] = int(m.group(1))

    # Parse individual steps
    for step_match in STEP_PATTERN.finditer(block_text):
        round_num = int(step_match.group(1))
        step_text = step_match.group(2)

        step = {
            "round": round_num,
            "has_think": bool(THINK_PATTERN.search(step_text)),
            "tool_call": None,
            "tool_result": None,
            "code": None,
            "code_result": None,
            "has_answer": bool(ANSWER_PATTERN.search(step_text)),
            "has_no_action": bool(NO_ACTION_PATTERN.search(step_text)),
            "tool_disabled": bool(TOOL_DISABLED_PATTERN.search(step_text)),
            "code_not_available": bool(CODE_NOT_AVAILABLE.search(step_text)),
            "code_error": False,
        }

        # Tool call
        tc = TOOL_CALL_PATTERN.search(step_text)
        if tc:
            step["tool_call"] = {"name": tc.group(1), "query": tc.group(2).strip()}

        # Tool result
        tr = TOOL_RESULT_PATTERN.search(step_text)
        if tr:
            step["tool_result"] = tr.group(1).strip()

        # Code
        code = CODE_PATTERN.search(step_text)
        if code:
            step["code"] = code.group(1).strip()

        # Code result
        cr = CODE_RESULT_PATTERN.search(step_text)
        if cr:
            cr_text = cr.group(1).strip()
            step["code_result"] = cr_text
            if CODE_ERROR_PATTERN.search(cr_text):
                step["code_error"] = True

        result["steps"].append(step)

    return result


def get_ground_truth_direction(label_value: int) -> str:
    """Convert label (1/-1/0) to direction string."""
    if label_value == 1:
        return "UP"
    elif label_value == -1:
        return "DOWN"
    else:
        return "FLAT"


def is_verdict_correct(verdict: str, recommendation: str, gt_direction: str) -> Optional[bool]:

    if verdict == "INCONCLUSIVE":
        return None

    rec = recommendation.upper()
    if rec == "BUY":
        if verdict == "SUPPORTED" and gt_direction == "UP":
            return True
        elif verdict == "SUPPORTED" and gt_direction == "DOWN":
            return False
        elif verdict == "REFUTED" and gt_direction == "DOWN":
            return True
        elif verdict == "REFUTED" and gt_direction == "UP":
            return False
    elif rec == "SELL":
        if verdict == "SUPPORTED" and gt_direction == "DOWN":
            return True
        elif verdict == "SUPPORTED" and gt_direction == "UP":
            return False
        elif verdict == "REFUTED" and gt_direction == "UP":
            return True
        elif verdict == "REFUTED" and gt_direction == "DOWN":
            return False
    elif rec == "HOLD":
        if verdict == "SUPPORTED" and gt_direction == "FLAT":
            return True
        elif verdict == "REFUTED" and gt_direction != "FLAT":
            return True

    return None  # Can't determine


def detect_errors(verification: Dict, gt_direction: str) -> List[str]:

    errors = []
    steps = verification["steps"]
    verdict = verification["final_verdict"]
    recommendation = verification["recommendation"]

    #  Error 1: EVIDENCE_FABRICATION
    # Agent gives SUPPORTED/REFUTED verdict without any successful tool use
    total_successful_tools = 0
    for step in steps:
        if step["tool_result"] and not step["tool_disabled"]:
            total_successful_tools += 1
        if step["code_result"] and not step["code_not_available"] and not step["code_error"]:
            total_successful_tools += 1

    if verdict in ("SUPPORTED", "REFUTED") and total_successful_tools == 0:
        errors.append("EVIDENCE_FABRICATION")

    # Check for fabricated numbers in think/answer without code execution
    has_code_success = any(
        s["code_result"] and not s["code_not_available"] and not s["code_error"]
        for s in steps
    )
    if not has_code_success and verdict in ("SUPPORTED", "REFUTED"):
        # Check if answer mentions specific return percentages
        for step in steps:
            if step["has_answer"]:
                # Look for fabricated return numbers in the answer
                pass  # Would need full answer text for deeper analysis

    # Error 2: TOOL_FAILURE_CASCADE
    # Tool fails (code error, tool disabled) and agent gives INCONCLUSIVE
    has_tool_failure = any(
        step["code_error"] or step["code_not_available"] or step["tool_disabled"]
        for step in steps
    )
    if has_tool_failure and verdict == "INCONCLUSIVE":
        errors.append("TOOL_FAILURE_CASCADE")

    # Error 3: VERDICT_LOGIC_ERROR
    # Agent has correct evidence but makes wrong verdict
    # This requires comparing verdict correctness with ground truth
    verdict_correct = is_verdict_correct(verdict, recommendation, gt_direction)
    if verdict_correct is False:
        # Verdict was wrong - check if agent had the right data
        if has_code_success:
            # Agent executed code successfully but still got wrong verdict
            errors.append("VERDICT_LOGIC_ERROR")

    #  Error 4: EVIDENCE_INSUFFICIENCY
    # Semantic search returns low-relevance results (all < 0.5)
    for step in steps:
        if step["tool_result"] and not step["tool_disabled"]:
            # Check relevance scores in search results
            relevance_scores = re.findall(r"relevance: ([\d.]+)", step["tool_result"])
            if relevance_scores:
                max_relevance = max(float(s) for s in relevance_scores)
                if max_relevance < 0.45:
                    errors.append("EVIDENCE_INSUFFICIENCY")
                    break

    # Error 5: CALCULATION_ERROR
    # Code executed but produced an error
    for step in steps:
        if step["code_error"]:
            errors.append("CALCULATION_ERROR")
            break

    # Error 6: NO_ACTION_LOOP
    # Agent stuck in NoAction loop (3+ consecutive NoAction rounds)
    consecutive_no_action = 0
    max_no_action = 0
    for step in steps:
        if step["has_no_action"]:
            consecutive_no_action += 1
            max_no_action = max(max_no_action, consecutive_no_action)
        else:
            consecutive_no_action = 0
    if max_no_action >= 3:
        errors.append("NO_ACTION_LOOP")

    return errors


def analyze_single_file(filepath: str) -> List[Dict]:
    """Analyze a single XML file and return analysis results for each verification."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        logger.error(f"Error reading {filepath}: {e}")
        return []

    # Get metadata
    report_id = ""
    ticker = ""
    earnings_date = ""
    experiment_id = ""

    m = REPORT_ID_PATTERN.search(content)
    if m:
        report_id = m.group(1).strip()
    m = TICKER_PATTERN.search(content)
    if m:
        ticker = m.group(1).strip()
    m = EARNINGS_DATE_PATTERN.search(content)
    if m:
        earnings_date = m.group(1).strip()
    m = EXPERIMENT_ID_PATTERN.search(content)
    if m:
        experiment_id = m.group(1).strip()

    # Get ground truth
    gt = {}
    for tf, pattern in [("Day", GT_DAY_LABEL), ("Week", GT_WEEK_LABEL), ("Month", GT_MONTH_LABEL)]:
        m = pattern.search(content)
        if m:
            try:
                gt[tf] = int(m.group(1).strip())
            except ValueError:
                gt[tf] = 0

    # Parse each verification block
    results = []
    for match in VERIFICATION_PATTERN.finditer(content):
        timeframe = match.group(1)
        block_text = match.group(2)

        verification = parse_verification_block(block_text, timeframe)

        # Get ground truth direction for this timeframe
        gt_label = gt.get(timeframe, 0)
        gt_direction = get_ground_truth_direction(gt_label)

        # Detect errors
        errors = detect_errors(verification, gt_direction)

        # Check verdict correctness
        verdict_correct = is_verdict_correct(
            verification["final_verdict"],
            verification["recommendation"],
            gt_direction,
        )

        results.append({
            "report_id": report_id,
            "ticker": ticker,
            "earnings_date": earnings_date,
            "experiment": experiment_id,
            "timeframe": timeframe,
            "recommendation": verification["recommendation"],
            "verdict": verification["final_verdict"],
            "gt_direction": gt_direction,
            "verdict_correct": verdict_correct,
            "rounds": verification["rounds"],
            "tool_usage": verification["tool_usage"],
            "errors": errors,
            "num_steps": len(verification["steps"]),
        })

    return results


def run_analysis(results_dir: str, experiment: str = "fincritic_full") -> None:
    """Run full process-level analysis on all XML files in a directory."""
    experiment_dir = os.path.join(results_dir, experiment)

    if not os.path.exists(experiment_dir):
        logger.error(f"Directory not found: {experiment_dir}")
        return

    xml_files = glob.glob(os.path.join(experiment_dir, "*.xml"))
    logger.info(f"Found {len(xml_files)} XML files in {experiment_dir}")

    all_results = []
    for filepath in xml_files:
        file_results = analyze_single_file(filepath)
        all_results.extend(file_results)

    logger.info(f"Analyzed {len(all_results)} verification instances")

    if not all_results:
        logger.warning("No results to analyze")
        return



    print("PROCESS-LEVEL ERROR ANALYSIS")


    total = len(all_results)
    verdicts = Counter(r["verdict"] for r in all_results)
    print(f"\nTotal verifications: {total}")
    print(f"Verdict distribution:")
    for v, count in verdicts.most_common():
        print(f"  {v}: {count} ({count/total*100:.1f}%)")

    # Correctness
    correct = sum(1 for r in all_results if r["verdict_correct"] is True)
    incorrect = sum(1 for r in all_results if r["verdict_correct"] is False)
    inconclusive = sum(1 for r in all_results if r["verdict_correct"] is None)
    decidable = correct + incorrect
    print(f"\nVerdict correctness:")
    print(f"  Correct: {correct} ({correct/total*100:.1f}%)")
    print(f"  Incorrect: {incorrect} ({incorrect/total*100:.1f}%)")
    print(f"  Inconclusive/Undetermined: {inconclusive} ({inconclusive/total*100:.1f}%)")
    if decidable > 0:
        print(f"  Accuracy (among decidable): {correct/decidable*100:.1f}%")



    print("ERROR TYPE DISTRIBUTION")


    error_counter = Counter()
    for r in all_results:
        for e in r["errors"]:
            error_counter[e] += 1

    items_with_errors = sum(1 for r in all_results if len(r["errors"]) > 0)
    print(f"\nVerifications with at least one error: {items_with_errors}/{total} ({items_with_errors/total*100:.1f}%)")
    print(f"\nError type breakdown:")
    for error_type, count in error_counter.most_common():
        print(f"  {error_type}: {count} ({count/total*100:.1f}%)")



    print("ERROR DISTRIBUTION BY TIMEFRAME")


    for tf in ["Day", "Week", "Month"]:
        tf_results = [r for r in all_results if r["timeframe"] == tf]
        if not tf_results:
            continue
        tf_errors = Counter()
        for r in tf_results:
            for e in r["errors"]:
                tf_errors[e] += 1

        tf_correct = sum(1 for r in tf_results if r["verdict_correct"] is True)
        tf_incorrect = sum(1 for r in tf_results if r["verdict_correct"] is False)
        tf_decidable = tf_correct + tf_incorrect
        tf_acc = tf_correct / tf_decidable * 100 if tf_decidable > 0 else 0

        print(f"\n  {tf} (n={len(tf_results)}, accuracy={tf_acc:.1f}%):")
        for error_type, count in tf_errors.most_common():
            print(f"    {error_type}: {count}")



    print("TOOL USAGE STATISTICS")


    avg_rounds = sum(r["rounds"] for r in all_results) / total
    avg_search = sum(r["tool_usage"]["semantic_search"] for r in all_results) / total
    avg_python = sum(r["tool_usage"]["python"] for r in all_results) / total
    avg_web = sum(r["tool_usage"]["web_search"] for r in all_results) / total

    print(f"\n  Average rounds per verification: {avg_rounds:.1f}")
    print(f"  Average semantic_search calls: {avg_search:.1f}")
    print(f"  Average python calls: {avg_python:.1f}")
    print(f"  Average web_search calls: {avg_web:.1f}")

    # Tool usage vs correctness
    print(f"\n  Tool usage vs verdict correctness:")
    for correct_val, label in [(True, "Correct"), (False, "Incorrect"), (None, "Inconclusive")]:
        subset = [r for r in all_results if r["verdict_correct"] is correct_val]
        if subset:
            avg_r = sum(r["rounds"] for r in subset) / len(subset)
            avg_s = sum(r["tool_usage"]["semantic_search"] for r in subset) / len(subset)
            avg_p = sum(r["tool_usage"]["python"] for r in subset) / len(subset)
            print(f"    {label} (n={len(subset)}): rounds={avg_r:.1f}, search={avg_s:.1f}, python={avg_p:.1f}")



    print("VERDICT LOGIC ERROR CASES (Evidence correct, verdict wrong)")


    logic_errors = [r for r in all_results if "VERDICT_LOGIC_ERROR" in r["errors"]]
    if logic_errors:
        for case in logic_errors[:10]:  # Show first 10
            print(f"\n  {case['report_id']} ({case['ticker']}) - {case['timeframe']}:")
            print(f"    Recommendation: {case['recommendation']}")
            print(f"    Verdict: {case['verdict']}")
            print(f"    Ground Truth: {case['gt_direction']}")
            print(f"    Other errors: {[e for e in case['errors'] if e != 'VERDICT_LOGIC_ERROR']}")
    else:
        print("  No verdict logic errors detected.")


    print("EVIDENCE FABRICATION CASES")


    fab_errors = [r for r in all_results if "EVIDENCE_FABRICATION" in r["errors"]]
    if fab_errors:
        for case in fab_errors[:10]:
            print(f"\n  {case['report_id']} ({case['ticker']}) - {case['timeframe']}:")
            print(f"    Recommendation: {case['recommendation']}")
            print(f"    Verdict: {case['verdict']}")
            print(f"    Ground Truth: {case['gt_direction']}")
    else:
        print("  No evidence fabrication detected in this experiment.")


    # Save detailed results to CSV

    try:
        import csv
        output_path = os.path.join(results_dir, f"process_analysis_{experiment}.csv")
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "report_id", "ticker", "earnings_date", "experiment",
                "timeframe", "recommendation", "verdict", "gt_direction",
                "verdict_correct", "rounds", "semantic_search", "python",
                "web_search", "errors", "num_steps"
            ])
            writer.writeheader()
            for r in all_results:
                writer.writerow({
                    "report_id": r["report_id"],
                    "ticker": r["ticker"],
                    "earnings_date": r["earnings_date"],
                    "experiment": r["experiment"],
                    "timeframe": r["timeframe"],
                    "recommendation": r["recommendation"],
                    "verdict": r["verdict"],
                    "gt_direction": r["gt_direction"],
                    "verdict_correct": r["verdict_correct"],
                    "rounds": r["rounds"],
                    "semantic_search": r["tool_usage"]["semantic_search"],
                    "python": r["tool_usage"]["python"],
                    "web_search": r["tool_usage"]["web_search"],
                    "errors": "|".join(r["errors"]) if r["errors"] else "NONE",
                    "num_steps": r["num_steps"],
                })
        print(f"\nDetailed results saved to: {output_path}")
    except Exception as e:
        logger.error(f"Failed to save CSV: {e}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Process-level error analysis for FinCritic")
    parser.add_argument("--results-dir", type=str, default="re/results",
                        help="Path to results directory")
    parser.add_argument("--experiment", type=str, default="fincritic_full",
                        help="Experiment to analyze")
    args = parser.parse_args()

    run_analysis(args.results_dir, args.experiment)


if __name__ == "__main__":
    main()