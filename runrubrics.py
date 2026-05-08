"""
run_rubrics_only.py
只跑 rubrics 质量评估，不跑 verification
断点续传：已有结果的 doc_id 会跳过

用法:
  python run_rubrics_only.py
  python run_rubrics_only.py --max-items 10
  python run_rubrics_only.py --worker-id 0
"""
import os
import re
import time
import logging
import argparse
import pandas as pd
from datetime import datetime
from openai import OpenAI
from bs4 import BeautifulSoup

from config import (
    APIConfig,
    SystemConfig,
    RUBRICS,
    RUBRICS_SCORE_FORMULA,
    RUBRICS_EVALUATION_PROTOCOL,
)
from rubrics_evaluator import RubricsEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RUBRICS_TOKEN_LIMIT = SystemConfig.RUBRICS_MAX_TOKENS
RESULTS_DIR = os.path.join(SystemConfig.RESULTS_PATH, "rubrics_only")


def build_rubrics_prompt(report_text: str, dimension: str) -> str:
    dim_config = RUBRICS[dimension]
    questions_text = ""
    for qid, q in dim_config["checklist"].items():
        questions_text += f"\n{qid}: {q['question']}\n   Guidance: {q['guidance']}\n"

    prompt = f"""You are an expert investment report quality evaluator.

## Task
Evaluate the following investment report on the dimension: **{dimension}**
Description: {dim_config['description']}

## Checklist Questions
{questions_text}

## Evaluation Protocol
{RUBRICS_EVALUATION_PROTOCOL}

## Report to Evaluate
<report>
{report_text}
</report>

Now evaluate each checklist question. Follow the output format strictly:
ITEM [ID] | ANSWER: [yes/no] | EVIDENCE: [quote from report] | REASON: [justification]
"""
    return prompt


def parse_rubrics_response(response: str, dimension: str) -> dict:
    dim_config = RUBRICS[dimension]
    checklist = dim_config["checklist"]
    total = dim_config["total_questions"]

    results = {}
    yes_count = 0

    for qid in checklist.keys():
        pattern = rf"(?:ITEM\s+)?{qid}\s*\|?\s*ANSWER\s*:\s*(yes|no)"
        match = re.search(pattern, response, re.IGNORECASE)

        if match:
            answer = match.group(1).lower()
        else:
            fallback = rf"{qid}\s*:\s*(yes|no)"
            fb_match = re.search(fallback, response, re.IGNORECASE)
            answer = fb_match.group(1).lower() if fb_match else "no"

        if answer == "yes":
            yes_count += 1

        evidence_pattern = rf"{qid}.*?EVIDENCE\s*:\s*[\"']?(.*?)[\"']?\s*\|\s*REASON"
        ev_match = re.search(evidence_pattern, response, re.IGNORECASE | re.DOTALL)
        evidence = ev_match.group(1).strip() if ev_match else ""

        reason_pattern = rf"{qid}.*?REASON\s*:\s*(.*?)(?:\n|$)"
        re_match = re.search(reason_pattern, response, re.IGNORECASE)
        reason = re_match.group(1).strip() if re_match else ""

        results[qid] = {
            "answer": answer,
            "evidence": evidence[:200],
            "reason": reason[:200],
        }

    score = round(1 + (yes_count / total) * 6)

    return {
        "dimension": dimension,
        "checklist_results": results,
        "yes_count": yes_count,
        "total_questions": total,
        "score": score,
        "raw_response": response,
    }


def evaluate_report_rubrics(client, model, report_text, cooldown=1.0):
    dims = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]
    all_results = {}
    scores = {}

    for dim in dims:
        prompt = build_rubrics_prompt(report_text, dim)

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=RUBRICS_TOKEN_LIMIT,
                )
                resp_text = response.choices[0].message.content.strip()
                break
            except Exception as e:
                logger.warning(f"API error for {dim} (attempt {attempt+1}): {e}")
                time.sleep(5 * (attempt + 1))
                resp_text = ""

        if resp_text:
            result = parse_rubrics_response(resp_text, dim)
        else:
            result = {
                "dimension": dim,
                "checklist_results": {},
                "yes_count": 0,
                "total_questions": RUBRICS[dim]["total_questions"],
                "score": 1,
                "raw_response": "",
            }

        all_results[dim] = result
        scores[dim] = result["score"]
        logger.info(f"  {dim}: {result['yes_count']}/{result['total_questions']} -> {result['score']}/7")

        if cooldown > 0:
            time.sleep(cooldown)

    overall = round(sum(scores.values()) / len(scores), 2)
    return {"dimensions": all_results, "scores": scores, "overall_score": overall}


def format_xml(doc_id, company, eval_result, human_scores):
    xml = f"""<ReportID>{doc_id}</ReportID>
<Company>{company}</Company>
<Timestamp>{datetime.now().isoformat()}</Timestamp>

<RubricsEvaluation>
"""
    for dim_name, dim_result in eval_result["dimensions"].items():
        xml += f'  <Dimension name="{dim_name}" score="{dim_result["score"]}">\n'
        xml += f"    <YesCount>{dim_result['yes_count']}/{dim_result['total_questions']}</YesCount>\n"
        for qid, qr in dim_result["checklist_results"].items():
            xml += f'    <Item id="{qid}" answer="{qr["answer"]}">\n'
            xml += f"      <Evidence><![CDATA[{qr['evidence']}]]></Evidence>\n"
            xml += f"      <Reason><![CDATA[{qr['reason']}]]></Reason>\n"
            xml += f"    </Item>\n"
        xml += f"  </Dimension>\n"

    xml += f"  <Scores>\n"
    for dim_name, score in eval_result["scores"].items():
        xml += f"    <{dim_name}>{score}</{dim_name}>\n"
    xml += f"    <Overall>{eval_result['overall_score']}</Overall>\n"
    xml += f"  </Scores>\n"
    xml += f"</RubricsEvaluation>\n\n"

    xml += f"<QualityScores>\n"
    for dim in ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]:
        xml += f"  <{dim}>{human_scores.get(dim, 0)}</{dim}>\n"
    xml += f"</QualityScores>\n"

    return xml


def clean_report_text(html_text):
    if not html_text or pd.isna(html_text):
        return ""
    soup = BeautifulSoup(str(html_text), "html.parser")
    return soup.get_text(separator=" ", strip=True)


def main():
    parser = argparse.ArgumentParser(description="Rubrics-only evaluation")
    parser.add_argument("--csv", type=str, default=SystemConfig.CSV_PATH)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Total number of parallel workers used for modulo sharding",
    )
    parser.add_argument("--results-dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--rubrics-modes",
        type=str,
        default=SystemConfig.RUBRICS_EVAL_MODES,
        help="Comma-separated modes: binary,weighted",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    logger.info(f"Loaded {len(df)} rows from {args.csv}")

    if args.start > 0:
        df = df.iloc[args.start:]
    if args.max_items:
        df = df.head(args.max_items)

    os.makedirs(args.results_dir, exist_ok=True)

    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.worker_id < 0 or args.worker_id >= args.num_workers:
        raise ValueError(
            f"--worker-id must be in [0, {args.num_workers - 1}], got {args.worker_id}"
        )

    if not APIConfig.SILICONFLOW_KEYS_POOL:
        raise ValueError(
            "No SiliconFlow API key configured. Set SILICONFLOW_API_KEY or "
            "SILICONFLOW_API_KEYS in your environment. See .env.example."
        )
    key_index = args.worker_id % len(APIConfig.SILICONFLOW_KEYS_POOL)
    api_key = APIConfig.SILICONFLOW_KEYS_POOL[key_index]
    logger.info(
        f"Worker {args.worker_id}/{args.num_workers} using API key index {key_index}"
    )
    client = OpenAI(api_key=api_key, base_url=APIConfig.SILICONFLOW_BASE_URL)
    modes = [m.strip().lower() for m in args.rubrics_modes.split(",") if m.strip()]
    evaluator = RubricsEvaluator(
        client=client,
        model=APIConfig.MODEL_NAME,
        temperature=0.1,
        cooldown=1.0,
        modes=modes,
    )

    processed = 0
    skipped = 0
    failed = 0

    for local_idx, (idx, row) in enumerate(df.iterrows()):
        global_idx = args.start + local_idx
        if global_idx % args.num_workers != args.worker_id:
            continue

        doc_id = str(row.get("doc_id", idx))
        company = str(row.get("company_name", ""))
        report_html = row.get("generated_report", "")

        output_path = os.path.join(args.results_dir, f"{doc_id}.xml")

        # 断点续传
        if os.path.exists(output_path) and not args.overwrite:
            skipped += 1
            continue

        report_text = clean_report_text(report_html)
        if not report_text or len(report_text) < 50:
            logger.warning(f"Skipping {doc_id}: report too short")
            skipped += 1
            continue

        human_scores = {}
        for dim in ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]:
            val = row.get(dim)
            if pd.notna(val):
                human_scores[dim] = float(val)

        logger.info(f"[{processed+1}] Evaluating {doc_id} ({company})...")

        try:
            eval_result = evaluator.evaluate_all_dimensions(report_text)
            rubrics_xml = evaluator.format_evaluation_xml(eval_result)
            xml_content = f"""<ReportID>{doc_id}</ReportID>
<Company>{company}</Company>
<Timestamp>{datetime.now().isoformat()}</Timestamp>

{rubrics_xml}

<QualityScores>
"""
            for dim in ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]:
                xml_content += f"  <{dim}>{human_scores.get(dim, 0)}</{dim}>\n"
            xml_content += "</QualityScores>\n"

            with open(output_path, "w", encoding="utf-8") as f:
                f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
                f.write("<RubricsReport>\n")
                f.write(xml_content)
                f.write("</RubricsReport>\n")

            processed += 1
            logger.info(f"  Saved: {output_path}")

        except Exception as e:
            logger.error(f"  Failed {doc_id}: {e}")
            failed += 1

    logger.info(f"\nDone. Processed={processed}, Skipped={skipped}, Failed={failed}")
    logger.info(f"Results in: {args.results_dir}")



if __name__ == "__main__":
    main()
