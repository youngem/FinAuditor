"""
Direct quality scorer used by the baseline_direct_scoring experiment.

This baseline asks the LLM to assign 1-7 quality scores directly, without the
rubrics checklist and without the verification/reasoning tool loop.
"""
import json
import logging
import re
import time
from typing import Dict
from xml.sax.saxutils import escape

from openai import OpenAI

from config import SystemConfig

logger = logging.getLogger(__name__)

QUALITY_DIMS = ["Clarity", "Logic", "Persuasiveness", "Readability", "Usefulness"]


def _cdata(text: str) -> str:
    return "<![CDATA[" + str(text or "").replace("]]>", "]]]]><![CDATA[>") + "]]>"


def _clamp_score(value) -> int:
    try:
        score = int(round(float(value)))
    except Exception:
        return 0
    return max(1, min(7, score))


class DirectScorer:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        temperature: float = 0.1,
        cooldown: float = 0.0,
        max_tokens: int = None,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.cooldown = cooldown
        self.max_tokens = max_tokens or getattr(SystemConfig, "RUBRICS_MAX_TOKENS", 4096)

    def evaluate(self, report_text: str) -> Dict:
        prompt = f"""
You are evaluating the quality of an investment report.

Score each dimension from 1 to 7, where 1 is very poor and 7 is excellent:
- Clarity
- Logic
- Persuasiveness
- Readability
- Usefulness

Do not use a checklist. Give a direct Likert-style judgment for each dimension.

Return ONLY valid JSON with this shape:
{{
  "Clarity": {{"score": 1, "reason": "..."}},
  "Logic": {{"score": 1, "reason": "..."}},
  "Persuasiveness": {{"score": 1, "reason": "..."}},
  "Readability": {{"score": 1, "reason": "..."}},
  "Usefulness": {{"score": 1, "reason": "..."}}
}}

Investment report:
{report_text[:20000]}
"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a strict financial report quality evaluator."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if self.cooldown > 0:
            time.sleep(self.cooldown)

        raw = response.choices[0].message.content or ""
        return self._parse_response(raw)

    def _parse_response(self, raw: str) -> Dict:
        data = None
        candidates = []

        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
        if fenced:
            candidates.append(fenced.group(1))

        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidates.append(raw[start : end + 1])

        for candidate in candidates:
            try:
                data = json.loads(candidate)
                break
            except Exception:
                continue

        result = {"raw_response": raw, "dimensions": {}, "parse_error": ""}
        if not isinstance(data, dict):
            result["parse_error"] = "Could not parse JSON response"
            return result

        for dim in QUALITY_DIMS:
            item = data.get(dim, {})
            if not isinstance(item, dict):
                item = {}
            result["dimensions"][dim] = {
                "score": _clamp_score(item.get("score")),
                "reason": str(item.get("reason", "")).strip(),
            }
        return result

    def format_evaluation_xml(self, eval_result: Dict) -> str:
        lines = ["<DirectScoringEvaluation>"]
        parse_error = eval_result.get("parse_error")
        if parse_error:
            lines.append(f"<Error>{escape(parse_error)}</Error>")
            lines.append(f"<RawResponse>{_cdata(eval_result.get('raw_response', ''))}</RawResponse>")

        dimensions = eval_result.get("dimensions", {})
        for dim in QUALITY_DIMS:
            item = dimensions.get(dim, {})
            score = item.get("score", 0)
            reason = item.get("reason", "")
            lines.append(f'<Dimension name="{escape(dim)}" score="{score}">')
            lines.append(f"<Reason>{_cdata(reason)}</Reason>")
            lines.append("</Dimension>")

        lines.append("</DirectScoringEvaluation>")
        return "\n".join(lines)
