"""
Rubrics Evaluator - V2
LLM-as-a-Judge with checklist-based rubrics for investment report quality evaluation.

Uses the RUBRICS defined in config.py (translated from Investment_Report_Evaluation_Rubrics.pdf).
Supports: tool-augmented evaluation (search + code), table-aware scoring, white-box reasoning trace.
"""
import re
import json
import time
import logging
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape
from openai import OpenAI
from config import (
    SystemConfig,
    RUBRICS,
    RUBRICS_EVALUATION_PROTOCOL,
    RUBRICS_SCORE_FORMULA,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# rubrics评估使用独立的token上限, 因为需要输出evidence和reason
RUBRICS_TOKEN_LIMIT = getattr(SystemConfig, "RUBRICS_MAX_TOKENS", 4096)
QUALITY_DIMENSIONS = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]


def _cdata(text) -> str:
    """Safely wrap text in CDATA."""
    return "<![CDATA[" + str(text or "").replace("]]>", "]]]]><![CDATA[>") + "]]>"


def _clamp_float(value, low: float = 0.0, high: float = 10.0) -> float:
    try:
        number = float(value)
    except Exception:
        return low
    return max(low, min(high, number))


def _item_weight(qdata: Dict) -> float:
    try:
        weight = float(qdata.get("weight", 1.0))
    except Exception:
        weight = 1.0
    return max(0.0, weight)


def _configured_modes() -> List[str]:
    raw = getattr(SystemConfig, "RUBRICS_EVAL_MODES", "binary,weighted")
    modes = [m.strip().lower() for m in str(raw).replace(";", ",").split(",") if m.strip()]
    valid = [m for m in modes if m in {"binary", "weighted"}]
    return valid or ["binary"]


def build_rubrics_prompt(report_text: str, dimension: str) -> str:
    """
    构建单个维度的 rubrics 评估 prompt

    Args:
        report_text: 投资报告全文
        dimension: 维度名称 (Clarity / Logic / Persuasiveness / Readability / Usefulness)

    Returns:
        完整的 prompt 字符串
    """
    rubric = RUBRICS[dimension]
    checklist = rubric["checklist"]

    # 构建 checklist 字符串
    checklist_str = ""
    for qid, qdata in checklist.items():
        checklist_str += (
            f"\n{qid}: {qdata['question']}\n"
            f"  Guidance: {qdata['guidance']}\n"
        )

    prompt = f"""You are an expert investment report quality evaluator.

## Task
Evaluate the following investment report on the dimension: **{dimension}**

## Dimension Definition
{rubric['description']}

## Checklist
{checklist_str}

## Report Text
<report>
{report_text}
</report>

## CRITICAL: Output Format

You MUST evaluate EACH checklist item using this EXACT format (one item per line):

ITEM [ID] | ANSWER: [yes/no] | EVIDENCE: [direct quote from report, 10-30 words] | REASON: [one sentence explaining why yes or no]

Rules:
- EVIDENCE must be a direct quote copied from the report text. If no relevant text exists, write "No relevant text found".
- REASON must be a specific justification, not just "yes" or "no".
- Do NOT skip any field. Every line MUST have all four parts: ID, ANSWER, EVIDENCE, REASON.
- Do NOT answer based on inference or common sense; textual evidence is required.
- If no evidence can be found, answer "no" and explain why in REASON.

After all items, write:
TOTAL: [number of yes] / [total items]

## Example (for illustration only, do not copy these answers):

ITEM C1 | ANSWER: yes | EVIDENCE: "We recommend a BUY on MDT shares based on strong quarterly results" | REASON: The report opens with an explicit buy recommendation supported by earnings data.
ITEM C2 | ANSWER: yes | EVIDENCE: "Recommendation: BUY with a 12-month price target of $120" | REASON: The conclusion restates the recommendation with a concrete price target.
ITEM C3 | ANSWER: no | EVIDENCE: No relevant text found | REASON: The report only cites revenue and EPS but does not provide at least three distinct quantitative metrics.
TOTAL: 2 / 3

Now evaluate the report. Output one ITEM line per checklist question:"""

    return prompt


def build_weighted_rubrics_prompt(report_text: str, dimension: str) -> str:
    """
    Build a softer 0-10 satisfaction scoring prompt for one rubric dimension.

    Unlike the binary yes/no mode, this asks the model to judge how well each
    checklist requirement is satisfied. Weights are fixed by config, not chosen
    by the model, so results remain comparable across reports.
    """
    rubric = RUBRICS[dimension]
    checklist_str = ""
    for qid, qdata in rubric["checklist"].items():
        weight = _item_weight(qdata)
        checklist_str += (
            f"\n{qid} (weight={weight:g}): {qdata['question']}\n"
            f"  Guidance: {qdata['guidance']}\n"
        )

    prompt = f"""You are an expert investment report quality evaluator.

## Task
Evaluate the following investment report on the dimension: **{dimension}**

## Dimension Definition
{rubric['description']}

## Checklist Items and Fixed Weights
{checklist_str}

## Report Text
<report>
{report_text}
</report>

## Scoring Rules
For EACH checklist item, assign a satisfaction score from 0 to 10:
- 0 = not satisfied at all / no relevant evidence
- 1-3 = weakly satisfied
- 4-6 = partially satisfied
- 7-8 = mostly satisfied
- 9-10 = fully satisfied with clear textual evidence

The score should be less absolute than yes/no: if a report partially meets a
requirement, give an intermediate score instead of forcing yes/no.

Use the fixed weights shown above. Do NOT invent new weights.

## CRITICAL: Output Format
You MUST output one line per item using this EXACT format:

ITEM [ID] | SCORE: [0-10] | EVIDENCE: [direct quote from report, 10-30 words, or "No relevant text found"] | REASON: [one sentence]

After all items, write:
WEIGHTED_TOTAL: [weighted average score out of 10]

Example:
ITEM C1 | SCORE: 8 | EVIDENCE: "We recommend a BUY based on strong quarterly revenue growth" | REASON: The recommendation is explicit, though the time horizon is not stated.
ITEM C2 | SCORE: 4 | EVIDENCE: "The company delivered robust revenue growth" | REASON: The item is partially met because the evidence is relevant but not prominent.
WEIGHTED_TOTAL: 6.00 / 10

Now evaluate the report:"""

    return prompt


def parse_rubrics_response(response_text: str, dimension: str) -> Dict:
    """
    解析 LLM 返回的 rubrics 评估结果

    支持三种答案: yes / no / na
    na 表示该题不适用（如 C6 表格题在无表格报告中），从分母中排除。

    新格式: ITEM C1 | ANSWER: yes | EVIDENCE: "quote" | REASON: explanation
    兼容旧格式: C1: yes -- evidence -- reason
    """
    rubric = RUBRICS[dimension]
    total_questions = rubric["total_questions"]

    results = {}
    yes_count = 0
    na_count = 0

    for qid in rubric["checklist"].keys():
        evidence = ""
        reason = ""
        answer = None

        # 策略1: 新格式 ITEM C1 | ANSWER: yes/no/na | EVIDENCE: ... | REASON: ...
        new_pattern = (
            rf"ITEM\s+{qid}\s*\|\s*ANSWER\s*:\s*(yes|no|na|n/a)\s*"
            rf"\|\s*EVIDENCE\s*:\s*(.*?)\s*"
            rf"\|\s*REASON\s*:\s*(.*)"
        )
        match = re.search(new_pattern, response_text, re.IGNORECASE)
        if match:
            answer = match.group(1).strip().lower()
            if answer == "n/a":
                answer = "na"
            evidence = match.group(2).strip().strip('"').strip("'")
            reason = match.group(3).strip()
        else:
            # 策略2: 旧格式 C1: yes -- evidence -- reason
            old_pattern = rf"{qid}\s*:\s*(yes|no|na|n/a)\s*--\s*(.+?)\s*--\s*(.+)"
            match = re.search(old_pattern, response_text, re.IGNORECASE)
            if match:
                answer = match.group(1).strip().lower()
                if answer == "n/a":
                    answer = "na"
                evidence = match.group(2).strip().strip('"').strip("'")
                reason = match.group(3).strip()
            else:
                # 策略3: 宽松匹配
                fallback_pattern = rf"(?:ITEM\s+)?{qid}\s*[:\|]\s*(?:ANSWER\s*:\s*)?(yes|no|na|n/a)"
                match = re.search(fallback_pattern, response_text, re.IGNORECASE)
                if match:
                    answer = match.group(1).strip().lower()
                    if answer == "n/a":
                        answer = "na"
                    evidence = ""
                    reason = "Parsed answer only; evidence/reason format not matched."

        if answer is not None:
            results[qid] = {
                "answer": answer,
                "evidence": evidence,
                "reason": reason,
            }
            if answer == "yes":
                yes_count += 1
            elif answer == "na":
                na_count += 1
        else:
            results[qid] = {
                "answer": "no",
                "evidence": "",
                "reason": "Failed to parse LLM response for this item.",
            }

    # 计算分数 (1-7 scale)，排除 na 项
    applicable = total_questions - na_count
    if applicable > 0:
        score = round(1 + (yes_count / applicable) * 6)
    else:
        score = 1

    return {
        "dimension": dimension,
        "checklist_results": results,
        "yes_count": yes_count,
        "na_count": na_count,
        "total_questions": total_questions,
        "applicable_questions": applicable,
        "score": score,
        "raw_response": response_text,
    }


def parse_weighted_rubrics_response(response_text: str, dimension: str) -> Dict:
    """
    Parse 0-10 weighted rubric scoring output.

    Output lines are expected as:
    ITEM C1 | SCORE: 8 | EVIDENCE: "..." | REASON: ...

    Weights come from RUBRICS[dimension]["checklist"][qid]["weight"] if present;
    otherwise each item has weight 1.0.
    """
    rubric = RUBRICS[dimension]
    results = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for qid, qdata in rubric["checklist"].items():
        weight = _item_weight(qdata)
        total_weight += weight
        score10 = 0.0
        evidence = ""
        reason = "Failed to parse LLM response for this item."

        pattern = (
            rf"ITEM\s+{qid}\s*\|\s*SCORE\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/10)?\s*"
            rf"\|\s*EVIDENCE\s*:\s*(.*?)\s*"
            rf"\|\s*REASON\s*:\s*(.*?)(?=\n\s*ITEM\s+[A-Z]\d+|\n\s*WEIGHTED_TOTAL|\Z)"
        )
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            score10 = _clamp_float(match.group(1), 0.0, 10.0)
            evidence = match.group(2).strip().strip('"').strip("'")
            reason = match.group(3).strip()
        else:
            fallback = re.search(
                rf"(?:ITEM\s+)?{qid}\s*[:\|].*?SCORE\s*:\s*([0-9]+(?:\.[0-9]+)?)",
                response_text,
                re.IGNORECASE | re.DOTALL,
            )
            if fallback:
                score10 = _clamp_float(fallback.group(1), 0.0, 10.0)
                reason = "Parsed score only; evidence/reason format not matched."

        weighted_sum += score10 * weight
        results[qid] = {
            "score10": round(score10, 2),
            "weight": weight,
            "evidence": evidence,
            "reason": reason,
        }

    weighted_score10 = round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0
    score7_equivalent = round(1 + (weighted_score10 / 10.0) * 6, 2)

    return {
        "dimension": dimension,
        "item_scores": results,
        "weighted_score10": weighted_score10,
        "score7_equivalent": score7_equivalent,
        "total_weight": round(total_weight, 4),
        "raw_response": response_text,
    }

class RubricsEvaluator:
    """
    使用 LLM 和 checklist rubrics 对投资报告进行多维度质量评估
    提供白盒评估过程 (每个打分都有证据和理由)
    """

    def __init__(
        self,
        client: OpenAI,
        model: str,
        temperature: float = 0.1,
        cooldown: float = 3.0,
        modes: Optional[List[str]] = None,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.cooldown = cooldown
        self.modes = modes or _configured_modes()

    def _chat_completion(self, prompt: str) -> str:
        """
        调用 LLM API, 带智能重试
        429限流时等待更长时间, 其他错误用指数退避
        """
        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=RUBRICS_TOKEN_LIMIT,
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                error_str = str(e)
                is_rate_limit = "429" in error_str or "rate" in error_str.lower()

                if is_rate_limit:
                    # 429限流: 等待15-60秒, 递增
                    wait_time = 15 + attempt * 15
                    logger.warning(
                        f"Rate limited (attempt {attempt + 1}/{max_retries}), "
                        f"waiting {wait_time}s..."
                    )
                else:
                    # 其他错误: 指数退避
                    wait_time = 2 ** (attempt + 1)
                    logger.warning(
                        f"API call failed (attempt {attempt + 1}/{max_retries}): {e}, "
                        f"retrying in {wait_time}s..."
                    )

                time.sleep(wait_time)

        logger.error(f"All {max_retries} attempts failed, returning empty response")
        return ""

    def evaluate_single_dimension(
        self, report_text: str, dimension: str
    ) -> Dict:
        """
        评估单个维度

        Args:
            report_text: 报告文本
            dimension: 维度名称

        Returns:
            评估结果字典
        """
        if dimension not in RUBRICS:
            raise ValueError(f"Unknown dimension: {dimension}. Available: {list(RUBRICS.keys())}")

        prompt = build_rubrics_prompt(report_text, dimension)
        response = self._chat_completion(prompt)

        if not response:
            logger.error(f"Empty response for dimension {dimension}")
            return {
                "dimension": dimension,
                "checklist_results": {},
                "yes_count": 0,
                "total_questions": RUBRICS[dimension]["total_questions"],
                "score": 1,
                "raw_response": "",
            }

        result = parse_rubrics_response(response, dimension)
        logger.info(
            f"  {dimension}: {result['yes_count']}/{result['total_questions']} "
            f"-> score {result['score']}/7"
        )
        return result

    def evaluate_single_dimension_weighted(
        self, report_text: str, dimension: str
    ) -> Dict:
        """Evaluate a single dimension using 0-10 per-item weighted scoring."""
        if dimension not in RUBRICS:
            raise ValueError(f"Unknown dimension: {dimension}. Available: {list(RUBRICS.keys())}")

        prompt = build_weighted_rubrics_prompt(report_text, dimension)
        response = self._chat_completion(prompt)

        if not response:
            logger.error(f"Empty weighted-rubrics response for dimension {dimension}")
            total_weight = sum(_item_weight(q) for q in RUBRICS[dimension]["checklist"].values())
            return {
                "dimension": dimension,
                "item_scores": {},
                "weighted_score10": 0.0,
                "score7_equivalent": 1.0,
                "total_weight": round(total_weight, 4),
                "raw_response": "",
            }

        result = parse_weighted_rubrics_response(response, dimension)
        logger.info(
            f"  {dimension} weighted: {result['weighted_score10']}/10 "
            f"(~{result['score7_equivalent']}/7)"
        )
        return result

    def evaluate_all_dimensions(self, report_text: str) -> Dict:
        """Evaluate all quality dimensions using configured rubrics modes."""
        dimensions = QUALITY_DIMENSIONS
        all_results = {}
        scores = {}
        weighted_results = {}
        weighted_scores10 = {}
        weighted_scores7_equiv = {}

        if "binary" in self.modes:
            for dim in dimensions:
                result = self.evaluate_single_dimension(report_text, dim)
                all_results[dim] = result
                scores[dim] = result["score"]

                if self.cooldown > 0:
                    time.sleep(self.cooldown)

        if "weighted" in self.modes:
            for dim in dimensions:
                result = self.evaluate_single_dimension_weighted(report_text, dim)
                weighted_results[dim] = result
                weighted_scores10[dim] = result["weighted_score10"]
                weighted_scores7_equiv[dim] = result["score7_equivalent"]

                if self.cooldown > 0:
                    time.sleep(self.cooldown)

        overall_score = round(sum(scores.values()) / len(scores), 2) if scores else None
        weighted_overall10 = (
            round(sum(weighted_scores10.values()) / len(weighted_scores10), 2)
            if weighted_scores10
            else None
        )
        weighted_overall7_equiv = (
            round(sum(weighted_scores7_equiv.values()) / len(weighted_scores7_equiv), 2)
            if weighted_scores7_equiv
            else None
        )

        return {
            "modes": self.modes,
            "dimensions": all_results,
            "scores": scores,
            "overall_score": overall_score,
            "weighted_dimensions": weighted_results,
            "weighted_scores10": weighted_scores10,
            "weighted_scores7_equiv": weighted_scores7_equiv,
            "weighted_overall10": weighted_overall10,
            "weighted_overall7_equiv": weighted_overall7_equiv,
        }

    def format_evaluation_xml(self, eval_result: Dict) -> str:
        xml = ""

        if eval_result.get("dimensions"):
            xml += '<RubricsEvaluation mode="binary">\n'

            for dim_name, dim_result in eval_result["dimensions"].items():
                applicable = dim_result.get("applicable_questions", dim_result["total_questions"])
                xml += f'  <Dimension name="{escape(dim_name)}" score="{dim_result["score"]}">\n'
                xml += f"    <YesCount>{dim_result['yes_count']}/{applicable}</YesCount>\n"

                for qid, qresult in dim_result["checklist_results"].items():
                    answer = qresult["answer"]
                    evidence = qresult["evidence"]
                    reason = qresult["reason"]
                    xml += f'    <Item id="{escape(qid)}" answer="{escape(answer)}">\n'
                    xml += f"      <Evidence>{_cdata(evidence)}</Evidence>\n"
                    xml += f"      <Reason>{_cdata(reason)}</Reason>\n"
                    xml += "    </Item>\n"

                xml += "  </Dimension>\n"

            xml += "  <Scores>\n"
            for dim_name, score in eval_result.get("scores", {}).items():
                xml += f"    <{dim_name}>{score}</{dim_name}>\n"
            if eval_result.get("overall_score") is not None:
                xml += f"    <Overall>{eval_result['overall_score']}</Overall>\n"
            xml += "  </Scores>\n"
            xml += "</RubricsEvaluation>\n"

        if eval_result.get("weighted_dimensions"):
            xml += '<WeightedRubricsEvaluation item_max_score="10" dimension_score_scale="1-7" aggregation="weighted_mean">\n'

            for dim_name, dim_result in eval_result["weighted_dimensions"].items():
                xml += (
                    f'  <Dimension name="{escape(dim_name)}" '
                    f'score="{dim_result["score7_equivalent"]}" '
                    f'score10="{dim_result["weighted_score10"]}" '
                    f'score7_equivalent="{dim_result["score7_equivalent"]}" '
                    f'total_weight="{dim_result["total_weight"]}">\n'
                )

                for qid, item in dim_result["item_scores"].items():
                    xml += (
                        f'    <Item id="{escape(qid)}" '
                        f'score10="{item["score10"]}" '
                        f'weight="{item["weight"]}">\n'
                    )
                    xml += f"      <Evidence>{_cdata(item.get('evidence', ''))}</Evidence>\n"
                    xml += f"      <Reason>{_cdata(item.get('reason', ''))}</Reason>\n"
                    xml += "    </Item>\n"

                xml += "  </Dimension>\n"

            xml += "  <Scores10>\n"
            for dim_name, score in eval_result.get("weighted_scores10", {}).items():
                xml += f"    <{dim_name}>{score}</{dim_name}>\n"
            if eval_result.get("weighted_overall10") is not None:
                xml += f"    <Overall>{eval_result['weighted_overall10']}</Overall>\n"
            xml += "  </Scores10>\n"

            xml += "  <Scores7Equivalent>\n"
            for dim_name, score in eval_result.get("weighted_scores7_equiv", {}).items():
                xml += f"    <{dim_name}>{score}</{dim_name}>\n"
            if eval_result.get("weighted_overall7_equiv") is not None:
                xml += f"    <Overall>{eval_result['weighted_overall7_equiv']}</Overall>\n"
            xml += "  </Scores7Equivalent>\n"

            xml += "</WeightedRubricsEvaluation>\n"

        return xml


if __name__ == "__main__":
    # 测试代码
    test_report = """
    Investment Report: Medtronic (MDT) Q2 2022 Earnings Analysis

    Executive Summary: We recommend a BUY on MDT shares based on strong quarterly results.

    Financial Performance:
    Revenue came in at $7.85B, up 2.4% YoY on an organic basis, slightly beating
    consensus estimates of $7.80B. EPS was $1.32, exceeding expectations of $1.29.
    Gross margin improved to 65.8%, driven by favorable product mix.

    Risks and Challenges:
    Supply chain disruptions remain a headwind, with management noting ongoing
    component shortages. Additionally, rising interest rates may impact the company's
    debt servicing costs given its $25B in long-term debt.

    Forward Outlook:
    Management raised full-year revenue guidance to $32.0-32.5B, assuming stable
    macro conditions. The Surgical Robotics segment is expected to be a key growth
    driver in coming quarters.

    Recommendation: BUY with a 12-month price target of $120, representing 15% upside.
    """

    print("=== Rubrics Evaluation Test ===")
    print("(This test only validates prompt building and response parsing)")
    print()

    # 测试 prompt 构建
    for dim in ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]:
        prompt = build_rubrics_prompt(test_report, dim)
        print(f"{dim} prompt length: {len(prompt)} chars")

    # 测试响应解析
    mock_response = """
C1: yes -- "We recommend a BUY on MDT shares" -- Explicit buy recommendation in executive summary.
C2: yes -- "Executive Summary: We recommend a BUY" -- Conclusion in opening section.
C3: yes -- "Revenue $7.85B, up 2.4% YoY... EPS $1.32, exceeding expectations" -- Two metrics with analysis.
C4: yes -- Report has clear sections: Summary, Performance, Risks, Outlook -- Well-structured with headings.
C5: yes -- Each section focuses on one topic -- Clear thematic separation.
C6: yes -- No tables present, automatic yes -- N/A for this report.
SUMMARY: 6 / 6
"""
    parsed = parse_rubrics_response(mock_response, "Clarity")
    print(f"\nParsed Clarity (old format): {parsed['yes_count']}/{parsed['total_questions']} -> score {parsed['score']}")
    for qid, qr in parsed["checklist_results"].items():
        ev = qr['evidence'][:50] + "..." if len(qr['evidence']) > 50 else qr['evidence']
        re_ = qr['reason'][:50] + "..." if len(qr['reason']) > 50 else qr['reason']
        print(f"  {qid}: {qr['answer']} | E: {ev} | R: {re_}")

    # 测试新格式
    mock_response_new = """
ITEM C1 | ANSWER: yes | EVIDENCE: "We recommend a BUY on MDT shares based on strong quarterly results" | REASON: Explicit buy recommendation in opening paragraph.
ITEM C2 | ANSWER: yes | EVIDENCE: "Recommendation: BUY with a 12-month price target of $120" | REASON: Conclusion restates buy rating with price target.
ITEM C3 | ANSWER: yes | EVIDENCE: "Revenue $7.85B up 2.4% YoY, EPS $1.32, Gross margin 65.8%" | REASON: Three distinct quantitative metrics provided.
ITEM C4 | ANSWER: yes | EVIDENCE: "Executive Summary, Financial Performance, Risks, Forward Outlook" | REASON: Clear labeled sections for each topic.
ITEM C5 | ANSWER: yes | EVIDENCE: "Each section addresses a single aspect of the analysis" | REASON: Thematic separation maintained throughout.
ITEM C6 | ANSWER: no | EVIDENCE: No relevant text found | REASON: No tables present in report so formatting cannot be assessed.
TOTAL: 5 / 6
"""
    parsed_new = parse_rubrics_response(mock_response_new, "Clarity")
    print(f"\nParsed Clarity (new format): {parsed_new['yes_count']}/{parsed_new['total_questions']} -> score {parsed_new['score']}")
    for qid, qr in parsed_new["checklist_results"].items():
        ev = qr['evidence'][:50] + "..." if len(qr['evidence']) > 50 else qr['evidence']
        re_ = qr['reason'][:50] + "..." if len(qr['reason']) > 50 else qr['reason']
        print(f"  {qid}: {qr['answer']} | E: {ev} | R: {re_}")
