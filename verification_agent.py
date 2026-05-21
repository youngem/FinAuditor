"""
verification_agent.py - V4
Layer 2: 投资建议验证 (ReAct推理 + 工具调用)

V4 changes vs V3:
  1. [FIX] 根据实验配置动态生成 SYSTEM_PROMPT, LLM 只知道自己能用的工具
  2. [NEW] zeroshot 模式: 单次 LLM 调用, 不进入多轮循环
  3. [FIX] ablation_no_code 时在 stock_summary 注入关键价格点
  4. [FIX] verify_recommendation 接收 experiment_config 以判断可用工具
"""
import re
import ast
import time
import json
import logging
from typing import Dict, List, Optional, Tuple
from openai import OpenAI
from config import SystemConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VerificationAgent:

    # 工具描述模板
    TOOL_DESC_CODE =  """### Python Code Execution
Execute Python code to analyze stock data. The DataFrame `df` is pre-loaded with columns: date, open, high, low, close, volume.

IMPORTANT: The stock data only contains prices BEFORE the earnings call date ({anchor_date}). You cannot see future prices. The `df` variable is already available, do NOT use import statements.

You can analyze historical trends:
- Calculate rolling averages, volatility, Bollinger Bands
- Find support/resistance levels
- Analyze price momentum and trend direction before earnings
- Check if recent price action suggests bullish or bearish sentiment

Example:
<code>
```python
# df is pre-loaded with historical data before earnings, no imports needed
recent = df.tail(30)
if len(recent) >= 2:
    start_price = recent.iloc[0]['close']
    end_price = recent.iloc[-1]['close']
    trend_pct = (end_price - start_price) / start_price * 100
    print(f"30-day trend before earnings: {{trend_pct:.2f}}%")
    print(f"Latest close: ${{end_price:.2f}}")
    avg_volume = recent['volume'].mean()
    print(f"Avg volume: {{avg_volume:.0f}}")
```
</code>"""

    TOOL_DESC_SEARCH = """### Semantic Search
Search the earnings call transcript for evidence. Returns relevant paragraphs with speaker and relevance score.

<tool_call>
{{"name": "semantic_search", "arguments": {{"query": "revenue growth guidance"}}}}
</tool_call>"""

    TOOL_DESC_WEB = """### Web Search
Search the web for external information when transcript lacks evidence.Do not use the information after the report date ({anchor_date})

<tool_call>
{{"name": "web_search", "arguments": {{"query": "company name earnings results"}}}}
</tool_call>"""

    TOOL_DESC_TABLES = """### Structured Financial Data (injected per report)

When [Report Tables] is present in the stock summary context:
- Read values directly from the markdown tables
- Use semantic_search for narrative context around the numbers
- No need to use code interpreter just to look up a number in the table

When [Inline Numbers] is present:
- The list shows {{value, context}} extracted from report paragraphs
- Use semantic_search to retrieve the full paragraph if you need more context

Tool selection rule:
- Verify a number exists in report -> semantic_search or read from [Report Tables]
- Compute price change percentage -> code interpreter
- Find macro/industry data -> web_search
- Read a specific table value -> read directly, no tool needed"""

    SYSTEM_PROMPT_BASE = """You are a Financial Report Auditor Agent. Your task is to assess whether an investment report's recommendation is well-grounded based on available evidence.

IMPORTANT: You can only see stock prices BEFORE the earnings call. You CANNOT see what happened after. Your job is to judge whether the recommendation has sufficient evidence and reasoning, not to predict the future.

## Available Tools
{tool_section}

## Critical Rules

1. **Plan Before Action**: You MUST write your reasoning in <think></think> tags before any tool call.

2. **One Tool Per Round**: You can only call ONE tool per round. After the tool returns, reflect on the result before calling another tool.

3. **Reflect After Execution**: After receiving tool output, analyze it thoroughly before proceeding.

4. **No Fabrication**: NEVER make up numbers or facts. Always use tools to get real data.

5. **Evidence Strategy**: Follow this order to gather evidence efficiently:
   Step 1: Search the transcript for evidence about the stated reason 
   
   STEP 2 - Check price data for additional context (SECONDARY):
  - Use Code Interpreter to examine pre-earnings price trends
  - This provides supplementary context only
  - Price data alone should NEVER determine your verdict
  - Example: Reason says "strong momentum" → 90-day trend is -15% → additional evidence AGAINST the stated reason
   Step 3: If needed, do one web search for additional context
   Step 4: Synthesize all evidence and give your verdict
   Do NOT repeat similar searches. Do NOT use the same tool more than 3 times. After gathering evidence from at least 2 different tools, you MUST give your final answer.

6. **DATE AWARENESS (CRITICAL)**:
   - The Anchor Date (earnings call date) is: {anchor_date}
   - Stock data only contains prices BEFORE this date.
   - Use historical data to analyze trends leading up to earnings.

## Output Format

For reasoning and planning:
<think>
Your step-by-step reasoning here...
</think>

For Python code execution:
<code>
```python
# Your code here
```
</code>

For tool calls:
<tool_call>
{{"name": "tool_name", "arguments": {{"query": "your query"}}}}
</tool_call>

For final answer (only after gathering evidence):
<answer>
<verdict>SUPPORTED / REFUTED / INCONCLUSIVE</verdict>
<confidence>HIGH / MEDIUM / LOW</confidence>
<reason>Your explanation based on evidence</reason>
<evidence>
- Source 1: "quote or calculation result"
- Source 2: "quote or calculation result"
</evidence>
</answer>

## Verification Logic

Assess whether the recommendation is well-grounded based on evidence:

SUPPORTED - The recommendation is well-supported when:
  - Transcript evidence confirms the stated reasoning (e.g., management guidance, revenue growth)
  - Historical price trend is consistent with the recommendation direction
  - The report's claims can be verified against transcript content

REFUTED - The recommendation lacks grounding when:
  - Transcript evidence contradicts the stated reasoning
  - Key financial data in the report is inconsistent with what was discussed

INCONCLUSIVE - When:
  - The transcript contains absolutely no information related to the recommendation
  - You found zero relevant evidence after using all available tools

NOTE: If you found ANY relevant evidence from transcript, price data, or web search, you MUST choose SUPPORTED or REFUTED. Mixed evidence is normal - weigh the evidence and make your best judgment.
"""

    SYSTEM_PROMPT_NO_TOOLS = """You are a Financial Report Auditor Agent. Your task is to assess whether an investment report's recommendation is well-grounded.

You have NO external tools available. You must reason based solely on the information provided to you.

IMPORTANT: The stock data summary only shows prices BEFORE the earnings call. You cannot see future prices.

## Critical Rules
1. Write your reasoning in <think></think> tags.
2. Do NOT attempt to call any tools. You have none.
3. Base your judgment on the data provided in the context.

## Output Format

<think>
Your step-by-step reasoning here...
</think>

<answer>
<verdict>SUPPORTED / REFUTED / INCONCLUSIVE</verdict>
<confidence>HIGH / MEDIUM / LOW</confidence>
<reason>Your explanation based on provided information</reason>
<evidence>
- Evidence 1: "reasoning based on provided data"
</evidence>
</answer>

## Verification Logic

- SUPPORTED: The stated reason appears consistent with provided information
- REFUTED: The stated reason contradicts or has no basis in provided information
- INCONCLUSIVE: Insufficient information to determine
- Judge the EVIDENCE for the REASON, not the market OUTCOME

NOTE: If the provided stock data summary or report content contains ANY relevant information, you MUST choose SUPPORTED or REFUTED. Make your best judgment based on available evidence.
"""

    ZEROSHOT_PROMPT = """You are a Financial Report Auditor. Assess this investment recommendation in ONE response.

**Recommendation**: {recommendation} ({timeframe}, next {days} trading days)
**Stated Reason**: {reason}
**Anchor Date (Earnings Call)**: {anchor_date}

## Provided Data 
{stock_summary}

Based on the historical data and the stated reason, assess whether this recommendation is well-grounded. You MUST choose SUPPORTED or REFUTED. Only use INCONCLUSIVE if there is absolutely no relevant information.

Output EXACTLY in this format (no other text):
<answer>
<verdict>SUPPORTED or REFUTED or INCONCLUSIVE</verdict>
<confidence>HIGH or MEDIUM or LOW</confidence>
<reason>one sentence explanation</reason>
<evidence>
- key evidence point
</evidence>
</answer>"""

    USER_PROMPT_TEMPLATE = """## Task: Assess {timeframe} Investment Recommendation

**Recommendation**: {recommendation}
**Stated Reason**: {reason}
**Timeframe**: Next {days} trading days
**Anchor Date (Earnings Call Date)**: {anchor_date}

## Available Data (historical only, before earnings call)
- {data_description}
{stock_summary}

## Execution Protocol (Follow Strictly)

1. **VERIFY THE STATED REASON** (anchor date: {anchor_date}):
   - {verify_instructions}
   - Focus on whether the SPECIFIC CLAIMS in the stated reason have evidence
   - Look for exact numbers, events, or statements mentioned in the reason

2. **VERDICT**:
   - Based on evidence found, judge whether the stated reason is grounded
   - Do NOT base your verdict on stock price direction
   - Provide verdict with specific evidence from tools
Please reason step by step. Use <think> for planning{tool_format_hint}.

Start by planning your verification approach."""

    CODE_RESULT_TEMPLATE = """Code execution result:
stdout:
```
{stdout}
```
stderr:
```
{stderr}
```"""

    EXTRACTION_PROMPT = """Extract investment recommendations from this report for THREE timeframes.

Report Text:
{report_text}

Output a valid JSON array with exactly 3 objects:
[
    {{"timeframe": "Day", "recommendation": "BUY/SELL/HOLD", "reason": "brief reason"}},
    {{"timeframe": "Week", "recommendation": "BUY/SELL/HOLD", "reason": "brief reason"}},
    {{"timeframe": "Month", "recommendation": "BUY/SELL/HOLD", "reason": "brief reason"}}
]

Rules:
- Use the report's own investment thesis / recommendation language. The reason must be supported by text in the report; do not invent a new reason.
- If the report has explicit Day / Week / Month recommendations, extract each one separately.
- If the report only gives one overall recommendation, use that same overall thesis for all three timeframes and say that no timeframe-specific reason was stated.
- Map LONG / OVERWEIGHT / OUTPERFORM / ACCUMULATE to BUY; SHORT / UNDERWEIGHT / UNDERPERFORM / REDUCE to SELL; NEUTRAL to HOLD.
- If a timeframe is not mentioned and no overall recommendation exists, default to "HOLD".
- Keep reasons concise (under 100 words).
- Output ONLY the JSON array, no other text"""

    ERROR_TYPES = {
        'TOOL_EXECUTION': 'Tool executed but produced wrong/unexpected result',
        'TOOL_SELECTION': 'Wrong tool chosen for the task',
        'OUTPUT_PARSING': 'Failed to parse tool output correctly',
        'NO_TOOL_USED': 'Verdict given without using any tools',
        'FABRICATION': 'Made up data without tool verification'
    }

    def __init__(
        self,
        client: OpenAI,
        model: str,
        temperature: float = 0.3,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        reasoning_cooldown: float = 1.0
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.reasoning_cooldown = reasoning_cooldown

        self.think_pattern = re.compile(r'<think>(.*?)</think>', re.DOTALL | re.IGNORECASE)
        self.code_pattern = re.compile(r'<code>\s*```python(.*?)```\s*</code>', re.DOTALL | re.IGNORECASE)
        self.code_pattern_alt = re.compile(r'<code>(.*?)</code>', re.DOTALL | re.IGNORECASE)
        self.code_pattern_bare = re.compile(r'```python\s*\n(.*?)```', re.DOTALL | re.IGNORECASE)
        self.tool_call_pattern = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.DOTALL | re.IGNORECASE)
        self.tool_call_pattern_bare = re.compile(
            r'\{\s*"name"\s*:\s*"(semantic_search|web_search)"\s*,\s*"arguments"\s*:\s*\{[^}]*\}\s*\}',
            re.DOTALL | re.IGNORECASE
        )
        self.answer_pattern = re.compile(r'<answer>(.*?)</answer>', re.DOTALL | re.IGNORECASE)
        self.verdict_pattern = re.compile(r'<verdict>(.*?)</verdict>', re.IGNORECASE)

        logger.info(f"VerificationAgent initialized with model: {model}")

    def _build_system_prompt(self, experiment_config: Dict, anchor_date: str) -> str:
        if experiment_config is None:
            experiment_config = {}

        use_tools = experiment_config.get('use_tools', True)
        reasoning_mode = experiment_config.get('reasoning_mode', 'react')

        if not use_tools or reasoning_mode == 'zeroshot':
            return self.SYSTEM_PROMPT_NO_TOOLS

        tool_sections = []

        has_search = experiment_config.get('use_semantic_search', True)
        has_code = experiment_config.get('use_code_interpreter', True)
        has_web = experiment_config.get('use_web_search', True)

        if has_code:
            tool_sections.append(self.TOOL_DESC_CODE.replace("{anchor_date}", anchor_date))
        if has_search:
            tool_sections.append(self.TOOL_DESC_SEARCH)
        if has_web:
            tool_sections.append(self.TOOL_DESC_WEB)

        if has_search or has_code:
            tool_sections.append(self.TOOL_DESC_TABLES)

        if not tool_sections:
            return self.SYSTEM_PROMPT_NO_TOOLS

        tool_section = "\n\n".join(tool_sections)
        prompt = self.SYSTEM_PROMPT_BASE.replace("{tool_section}", tool_section)
        prompt = prompt.replace("{anchor_date}", anchor_date)
        return prompt

    def _build_user_prompt(self, timeframe, recommendation, reason, days,
                           stock_summary, anchor_date, experiment_config):
        if experiment_config is None:
            experiment_config = {}

        use_tools = experiment_config.get('use_tools', True)
        has_search = experiment_config.get('use_semantic_search', True)
        has_code = experiment_config.get('use_code_interpreter', True)
        has_web = experiment_config.get('use_web_search', True)

        data_parts = []
        if has_search:
            data_parts.append("Transcript: Earnings call transcript (searchable via semantic_search)")
        if has_code:
            data_parts.append("Stock Data: Historical prices in DataFrame `df`")
        if has_web:
            data_parts.append("Web: External information via web_search")
        if not data_parts:
            data_parts.append("Stock Data Summary (read-only, provided below)")

        data_description = "\n- ".join(data_parts)

        verify_parts = []
        if has_search:
            verify_parts.append(
                "Search the earnings call transcript for evidence supporting "
                "or contradicting the stated reason for this recommendation."
            )
        if has_code:
            verify_parts.append(
                f"Analyze the historical stock price trend BEFORE the earnings call "
                f"({anchor_date}). Check price momentum, volatility, and whether "
                f"the trend is consistent with the recommendation direction."
            )
        if has_web:
            verify_parts.append(
                "Search the web for relevant market conditions, industry news, "
                "or analyst opinions around the time of this earnings call."
            )
        if not verify_parts:
            verify_parts.append(
                "Based on the provided historical stock data summary and report content, "
                "assess whether the recommendation is well-grounded."
            )

        verify_instructions = "\n   - ".join(verify_parts)

        format_parts = []
        if has_code:
            format_parts.append("<code> for Python")
        if has_search or has_web:
            format_parts.append("<tool_call> for search")
        if format_parts:
            tool_format_hint = ", " + ", ".join(format_parts)
        else:
            tool_format_hint = ""

        return self.USER_PROMPT_TEMPLATE.format(
            timeframe=timeframe,
            recommendation=recommendation,
            reason=reason,
            days=days,
            data_description=data_description,
            stock_summary=stock_summary,
            anchor_date=anchor_date,
            verify_instructions=verify_instructions,
            tool_format_hint=tool_format_hint,
        )

    def _chat_completion(self, messages: List[Dict], temperature: Optional[float] = None) -> str:
        temp = temperature if temperature is not None else self.temperature

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=SystemConfig.MAX_TOKENS
                )
                if self.reasoning_cooldown > 0:
                    time.sleep(self.reasoning_cooldown)
                return response.choices[0].message.content.strip()

            except Exception as e:
                error_msg = str(e).lower()
                if "rate limit" in error_msg or "429" in error_msg:
                    wait_time = self.retry_delay * (2 ** attempt)
                    logger.warning(f"Rate limited, waiting {wait_time}s")
                    time.sleep(wait_time)
                    continue
                elif "timeout" in error_msg or "connection" in error_msg:
                    logger.warning(f"Connection error, retrying")
                    time.sleep(self.retry_delay)
                    continue
                else:
                    logger.error(f"API error: {e}")
                    raise

        raise RuntimeError(f"Failed after {self.max_retries} retries")

    def _build_extraction_context(self, report_text: str, max_chars: int = 16000) -> str:
        """Build a recommendation-focused context without losing final sections.

        Many reports put the actual investment recommendation / conclusion near
        the end. The old front-only 8k truncation could miss that section and
        cause the model to invent or extract the wrong stated reason. This keeps
        the beginning, recommendation-related snippets, and the ending.
        """
        report_text = re.sub(r"\s+", " ", str(report_text or "")).strip()
        if len(report_text) <= max_chars:
            return report_text

        head_chars = 4500
        tail_chars = 6500
        snippet_radius = 650
        max_snippets = 8

        keyword_re = re.compile(
            r"\b("
            r"recommendation|recommend|rating|investment\s+decision|investment\s+thesis|"
            r"final\s+recommendation|conclusion|next\s+day|next\s+week|next\s+month|"
            r"buy|sell|hold|long|short|neutral|outperform|underperform|overweight|underweight|accumulate|reduce"
            r")\b",
            re.IGNORECASE,
        )

        head = report_text[:head_chars]
        tail_start = max(0, len(report_text) - tail_chars)
        tail = report_text[tail_start:]

        snippets = []
        used_intervals = [(0, head_chars), (tail_start, len(report_text))]
        matches = list(keyword_re.finditer(report_text))
        # Prefer later matches because the final recommendation is often there,
        # but keep a few early ones for context.
        selected = matches[:3] + matches[-max_snippets:]
        seen_centers = set()
        for m in selected:
            center = m.start()
            if center in seen_centers:
                continue
            seen_centers.add(center)
            start = max(0, center - snippet_radius)
            end = min(len(report_text), center + snippet_radius)
            # Skip snippets already covered by head/tail.
            if any(start >= a and end <= b for a, b in used_intervals):
                continue
            snippets.append(report_text[start:end])
            used_intervals.append((start, end))
            if len(snippets) >= max_snippets:
                break

        parts = [
            "[BEGINNING OF REPORT]\n" + head,
            *[
                f"[RECOMMENDATION-RELATED SNIPPET {i + 1}]\n{s}"
                for i, s in enumerate(snippets)
            ],
            "[ENDING OF REPORT]\n" + tail,
        ]
        context = "\n\n...\n\n".join(parts)
        if len(context) > max_chars:
            # Preserve the end even after final clipping.
            keep_head = max_chars - tail_chars - 200
            context = context[:keep_head] + "\n\n... [middle clipped] ...\n\n[ENDING OF REPORT]\n" + tail
        return context

    def _json_array_from_response(self, response: str) -> List[Dict]:
        response = response.strip()
        response = re.sub(r"^```json\s*", "", response, flags=re.IGNORECASE)
        response = re.sub(r"^```\s*", "", response)
        response = re.sub(r"\s*```$", "", response)

        try:
            parsed = json.loads(response)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass

        decoder = json.JSONDecoder()
        for i, ch in enumerate(response):
            if ch != "[":
                continue
            try:
                parsed, _ = decoder.raw_decode(response[i:])
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                continue
        raise ValueError("Could not parse JSON array from extraction response")

    def _normalize_timeframe(self, value: str) -> Optional[str]:
        text = str(value or "").strip().lower()
        if "day" in text or "1d" in text or "short-term" in text:
            return "Day"
        if "week" in text or "7d" in text or "near-term" in text:
            return "Week"
        if "month" in text or "30d" in text or "medium-term" in text:
            return "Month"
        return None

    def _normalize_recommendation(self, value: str) -> str:
        text = str(value or "").strip().upper()
        if text in {"BUY", "SELL", "HOLD"}:
            return text
        # Guard against prompt-placeholder style outputs such as "BUY/SELL/HOLD".
        if "BUY/SELL/HOLD" in text or {"BUY", "SELL", "HOLD"}.issubset(set(re.findall(r"\b(BUY|SELL|HOLD)\b", text))):
            return "HOLD"

        low = text.lower()
        buy_terms = ["buy", "long", "bullish", "outperform", "overweight", "accumulate", "positive"]
        sell_terms = ["sell", "short", "bearish", "underperform", "underweight", "reduce", "negative"]
        hold_terms = ["hold", "neutral", "market perform", "equal weight"]

        has_buy = any(re.search(rf"\b{re.escape(t)}\b", low) for t in buy_terms)
        has_sell = any(re.search(rf"\b{re.escape(t)}\b", low) for t in sell_terms)
        has_hold = any(re.search(rf"\b{re.escape(t)}\b", low) for t in hold_terms)

        if has_buy and not has_sell and not has_hold:
            return "BUY"
        if has_sell and not has_buy and not has_hold:
            return "SELL"
        if has_hold and not has_buy and not has_sell:
            return "HOLD"
        return "HOLD"

    def _clean_extracted_reason(self, reason) -> str:
        text = str(reason or "").strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            return "Not specified"
        words = text.split()
        if len(words) > 110:
            text = " ".join(words[:110]) + "..."
        return text

    def _fallback_extract_recommendations(self, report_text: str) -> List[Dict]:
        """Rule-based fallback used only if LLM JSON extraction fails."""
        text = re.sub(r"\s+", " ", str(report_text or "")).strip()
        search_text = text[-9000:] if len(text) > 9000 else text

        by_tf = {}
        for tf in ["Day", "Week", "Month"]:
            pat = re.compile(
                rf"(?:next\s+)?{tf}\s*[:\-–]\s*"
                rf"(?P<rec>buy|sell|hold|long|short|neutral|outperform|underperform|accumulate|reduce)"
                rf"(?P<reason>.*?)(?=(?:next\s+)?(?:day|week|month)\s*[:\-–]|final\s+recommendation|recommendation\s*:|conclusion\s*:|$)",
                re.IGNORECASE,
            )
            m = pat.search(search_text)
            if m:
                by_tf[tf] = {
                    "timeframe": tf,
                    "recommendation": self._normalize_recommendation(m.group("rec")),
                    "reason": self._clean_extracted_reason(m.group("reason").strip(" ;,.:-") or "Timeframe-specific recommendation stated in report"),
                }

        if len(by_tf) < 3:
            sentences = re.split(r"(?<=[.!?])\s+", search_text)
            keyword_re = re.compile(
                r"\b(final recommendation|recommend|rating|conclusion|investment thesis|buy|sell|hold|long|short|neutral|outperform|underperform)\b",
                re.IGNORECASE,
            )
            candidates = [s for s in sentences if keyword_re.search(s)]
            overall = candidates[-1] if candidates else "No explicit recommendation reason found"
            overall_rec = self._normalize_recommendation(overall)
            overall_reason = self._clean_extracted_reason(overall)
            for tf in ["Day", "Week", "Month"]:
                by_tf.setdefault(
                    tf,
                    {
                        "timeframe": tf,
                        "recommendation": overall_rec,
                        "reason": overall_reason,
                    },
                )

        return [by_tf[tf] for tf in ["Day", "Week", "Month"]]

    def extract_recommendations(self, report_text: str) -> List[Dict]:
        extraction_text = self._build_extraction_context(report_text)

        prompt = self.EXTRACTION_PROMPT.format(report_text=extraction_text)

        try:
            response = self._chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )

            recommendations = self._json_array_from_response(response)
            if not isinstance(recommendations, list):
                raise ValueError("Response is not a list")

            valid_by_timeframe = {}
            for rec in recommendations:
                if isinstance(rec, dict) and 'timeframe' in rec:
                    timeframe = self._normalize_timeframe(rec.get('timeframe', ''))
                    if not timeframe:
                        continue
                    recommendation = self._normalize_recommendation(rec.get('recommendation', 'HOLD'))
                    reason = self._clean_extracted_reason(rec.get('reason', 'Not specified'))

                    valid_by_timeframe[timeframe] = {
                        'timeframe': timeframe,
                        'recommendation': recommendation,
                        'reason': reason
                    }

            for tf in ['Day', 'Week', 'Month']:
                if tf not in valid_by_timeframe:
                    valid_by_timeframe[tf] = {
                        'timeframe': tf,
                        'recommendation': 'HOLD',
                        'reason': 'Not explicitly mentioned'
                    }

            valid_recs = [valid_by_timeframe[tf] for tf in ['Day', 'Week', 'Month']]
            logger.info(f"Extracted {len(valid_recs)} recommendations")
            return valid_recs

        except Exception as e:
            logger.error(f"Failed to extract recommendations: {e}")
            return self._fallback_extract_recommendations(report_text)

    def _parse_code(self, text: str) -> Optional[str]:
        match = self.code_pattern.search(text)
        if match:
            return match.group(1).strip()
        match = self.code_pattern_alt.search(text)
        if match:
            code = match.group(1).strip()
            code = re.sub(r'^```python\s*', '', code)
            code = re.sub(r'^```\s*', '', code)
            code = re.sub(r'\s*```$', '', code)
            if code.strip():
                return code
        match = self.code_pattern_bare.search(text)
        if match:
            return match.group(1).strip()
        return None

    def _parse_tool_call(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        xml_block = re.search(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.DOTALL | re.IGNORECASE)
        if xml_block:
            raw_json = xml_block.group(1).strip()
            # Some Qwen-family models copy Python-format escaped JSON from the
            # prompt and emit doubled braces: {{"name": ..., "arguments": {{...}}}}
            # Normalize that into valid JSON before parsing.
            candidates = [
                raw_json,
                raw_json.replace("{{", "{").replace("}}", "}"),
            ]
            for candidate in candidates:
                try:
                    tool_json = json.loads(candidate)
                    tool_name = tool_json.get('name', '')
                    arguments = tool_json.get('arguments', {})
                    query = arguments.get('query', '')
                    if tool_name and query:
                        return tool_name, query
                except json.JSONDecodeError:
                    continue

        match = self.tool_call_pattern.search(text)
        if not match:
            match = self.tool_call_pattern_bare.search(text)
            if match:
                try:
                    tool_json = json.loads(match.group(0))
                    tool_name = tool_json.get('name', '')
                    arguments = tool_json.get('arguments', {})
                    query = arguments.get('query', '')
                    return tool_name, query
                except json.JSONDecodeError:
                    pass

            xml_name_match = re.search(
                r'<tool_call>\s*<name>(.*?)</name>\s*<arguments>\s*<query>(.*?)</query>\s*</arguments>\s*</tool_call>',
                text, re.DOTALL | re.IGNORECASE)
            if xml_name_match:
                return xml_name_match.group(1).strip(), xml_name_match.group(2).strip()

            return None, None
        try:
            tool_json = json.loads(match.group(1))
            tool_name = tool_json.get('name', '')
            arguments = tool_json.get('arguments', {})
            query = arguments.get('query', '')
            return tool_name, query
        except json.JSONDecodeError:
            return None, None

    def _parse_answer(self, text: str) -> Tuple[str, str]:
        answer_match = self.answer_pattern.search(text)
        if not answer_match:
            return 'INCONCLUSIVE', ''
        answer_content = answer_match.group(1)
        verdict_match = self.verdict_pattern.search(answer_content)
        if verdict_match:
            verdict = verdict_match.group(1).strip().upper()
            if verdict in ['SUPPORTED', 'REFUTED', 'INCONCLUSIVE']:
                return verdict, answer_content
            if 'SUPPORTED' in verdict:
                return 'SUPPORTED', answer_content
            if 'REFUTED' in verdict:
                return 'REFUTED', answer_content
            return 'INCONCLUSIVE', answer_content
    def _execute_code(self, code: str, tools: Dict) -> str:
        interpreter = tools.get("code_interpreter")
        stock_df = tools.get("stock_df")
        if not interpreter or stock_df is None:
            return "Error: Code interpreter not available"
        result = interpreter.execute_python_code(code, stock_df)
        if result['success']:
            return self.CODE_RESULT_TEMPLATE.format(stdout=result['result'], stderr='')
        else:
            return self.CODE_RESULT_TEMPLATE.format(stdout='', stderr=result['error'])

    def _execute_search(self, tool_name: str, query: str, tools: Dict) -> str:
        if tool_name == "semantic_search":
            engine = tools.get("semantic_search")
            if not engine:
                return "Error: Semantic search not available"
            results = engine.search(query, top_k=3)
            if not results:
                return f"No relevant results found for '{query}'"
            output = f"Semantic search results for '{query}':\n\n"
            for i, res in enumerate(results, 1):
                speaker = res.get('speaker', 'Unknown')
                text = res.get('text', '')[:300]
                score = res.get('score', 0)
                output += f"{i}. [{speaker}] (relevance: {score:.2f})\n"
                output += f"   \"{text}...\"\n\n"
            return output

        elif tool_name == "web_search":
            ws = tools.get("web_search")
            if not ws:
                return "Error: Web search not available"
            try:
                results = ws.search(query, top_k=3)
            except Exception as e:
                return f"Web search error: {e}"
            if not results:
                return f"No web results found for '{query}'"
            output = f"Web search results for '{query}':\n\n"
            for i, r in enumerate(results, 1):
                output += f"{i}. [{r.get('title', 'Untitled')}]\n"
                output += f"   {r.get('snippet', '')[:200]}...\n\n"
            return output

        return f"Error: Unknown tool '{tool_name}'"

    def _has_answer(self, text: str) -> bool:
        return bool(self.answer_pattern.search(text))

    def _verify_zeroshot(self, timeframe, recommendation, reason, days,
                         stock_summary, anchor_date) -> str:
        prompt = self.ZEROSHOT_PROMPT.format(
            timeframe=timeframe,
            recommendation=recommendation,
            reason=reason,
            days=days,
            stock_summary=stock_summary,
            anchor_date=anchor_date,
        )

        response = self._chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )

        final_verdict, answer_content = self._parse_answer(response)

        trace = f"""<Verification timeframe="{timeframe}">
<Recommendation>{recommendation}</Recommendation>
<StatedReason><![CDATA[{reason}]]></StatedReason>
<AnchorDate>{anchor_date}</AnchorDate>
<ReasoningTrace>
<Step round="1">
<Mode>zeroshot</Mode>
<RawResponse><![CDATA[{response}]]></RawResponse>
<Answer>
{answer_content}
</Answer>
</Step>
</ReasoningTrace>
<FinalVerdict>{final_verdict}</FinalVerdict>
<ToolUsage>
<SemanticSearch>0</SemanticSearch>
<PythonInterpreter>0</PythonInterpreter>
<WebSearch>0</WebSearch>
</ToolUsage>
<Errors>None</Errors>
<Rounds>1</Rounds>
</Verification>"""
        return trace

    def verify_recommendation(
        self,
        timeframe: str,
        recommendation: str,
        reason: str,
        tools: Dict,
        stock_summary: str = "",
        use_tools: bool = True,
        max_rounds: int = None,
        earnings_date: str = None,
        experiment_config: Dict = None,
    ) -> str:
        if max_rounds is None:
            max_rounds = SystemConfig.MAX_REASONING_STEPS

        days_map = {'Day': 1, 'Week': 7, 'Month': 30}
        days = days_map.get(timeframe, 7)

        anchor_date = earnings_date if earnings_date else "unknown"

        reasoning_mode = "react"
        if experiment_config:
            reasoning_mode = experiment_config.get('reasoning_mode', 'react')

        if reasoning_mode == "zeroshot":
            return self._verify_zeroshot(
                timeframe, recommendation, reason, days,
                stock_summary, anchor_date
            )

            # direct 模式: 有工具但限制轮次，不鼓励多步推理
        if reasoning_mode == "direct":
            max_rounds = min(max_rounds, 5)

        system_prompt = self._build_system_prompt(experiment_config, anchor_date)

        user_prompt = self._build_user_prompt(
            timeframe, recommendation, reason, days,
            stock_summary, anchor_date, experiment_config
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        trace = f"""<Verification timeframe="{timeframe}">
<Recommendation>{recommendation}</Recommendation>
<StatedReason><![CDATA[{reason}]]></StatedReason>
<AnchorDate>{anchor_date}</AnchorDate>
<ReasoningTrace>
"""

        tool_usage = {"semantic_search": 0, "python_interpreter": 0, "web_search": 0}
        errors = []
        rounds = 0
        consecutive_no_action = 0
        final_verdict = "INCONCLUSIVE"
        answer_content = ""
        force_final_sent = False

        while rounds < max_rounds:
            rounds += 1
            try:
                response = self._chat_completion(messages, temperature=self.temperature)
                messages.append({"role": "assistant", "content": response})

                think_match = self.think_pattern.search(response)
                think_content = think_match.group(1).strip() if think_match else ""

                trace += f"<Step round=\"{rounds}\">\n"
                if think_content:
                    trace += f"<Think><![CDATA[{think_content}]]></Think>\n"

                if self._has_answer(response):
                    final_verdict, answer_content = self._parse_answer(response)
                    trace += f"<Answer>\n{answer_content}\n</Answer>\n"
                    consecutive_no_action = 0

                    if use_tools and sum(tool_usage.values()) == 0:
                        errors.append('NO_TOOL_USED')
                        nudge = "You must use at least one tool to gather evidence before giving your final answer. Please use one of the available tools first."
                        messages.append({"role": "user", "content": nudge})
                        trace += f"<SystemNudge>{nudge}</SystemNudge>\n</Step>\n"
                        continue

                    trace += "</Step>\n"
                    break

                code = self._parse_code(response)
                if code:
                    trace += f"<Code><![CDATA[\n{code}\n]]></Code>\n"
                    consecutive_no_action = 0
                    if use_tools:
                        result = self._execute_code(code, tools)
                        tool_usage["python_interpreter"] += 1
                    else:
                        result = "Tools disabled for this experiment."
                    trace += f"<CodeResult><![CDATA[\n{result}\n]]></CodeResult>\n"
                    messages.append({"role": "user", "content": result})
                    if use_tools and not force_final_sent and sum(tool_usage.values()) >= 4:
                        final_nudge = (
                            "You have gathered enough evidence. Do NOT call more tools. "
                            "Now provide the final answer only, using the exact <answer> format."
                        )
                        messages.append({"role": "user", "content": final_nudge})
                        trace += f"<SystemNudge>{final_nudge}</SystemNudge>\n"
                        force_final_sent = True
                    trace += "</Step>\n"
                    continue

                tool_name, query = self._parse_tool_call(response)
                if tool_name and query:
                    trace += f"<ToolCall name=\"{tool_name}\">{query}</ToolCall>\n"
                    consecutive_no_action = 0
                    if use_tools:
                        result = self._execute_search(tool_name, query, tools)
                        if tool_name in tool_usage:
                            tool_usage[tool_name] += 1
                    else:
                        result = "Tools disabled for this experiment."
                    trace += f"<ToolResult><![CDATA[\n{result}\n]]></ToolResult>\n"
                    messages.append({"role": "user", "content": result})
                    if use_tools and not force_final_sent:
                        used_tools = sum(1 for v in tool_usage.values() if v > 0)
                        total_tools = sum(tool_usage.values())
                        repeated_same_tool = tool_name in tool_usage and tool_usage[tool_name] >= 3
                        if total_tools >= 4 or used_tools >= 2 or repeated_same_tool:
                            final_nudge = (
                                "You have gathered enough evidence. Do NOT call more tools or repeat searches. "
                                "Now provide the final answer only, using the exact <answer> format."
                            )
                            messages.append({"role": "user", "content": final_nudge})
                            trace += f"<SystemNudge>{final_nudge}</SystemNudge>\n"
                            force_final_sent = True
                    trace += "</Step>\n"
                    continue

                consecutive_no_action += 1
                raw_preview = response[:200].replace("]]>", "]]&gt;")
                trace += f"<NoAction/>\n"
                trace += f"<RawResponsePreview><![CDATA[{raw_preview}]]></RawResponsePreview>\n"

                if consecutive_no_action >= 3:
                    errors.append('CONSECUTIVE_NO_ACTION')
                    trace += f"<SystemNote>Terminated: {consecutive_no_action} consecutive rounds with no parseable action</SystemNote>\n"
                    trace += "</Step>\n"
                    break

                if rounds < max_rounds - 1:
                    nudge = (
                        "Your response could not be parsed. You MUST use one of these EXACT formats:\n\n"
                        "For code:\n<code>\n```python\n# your code\n```\n</code>\n\n"
                        "For search:\n<tool_call>\n{\"name\": \"semantic_search\", \"arguments\": {\"query\": \"your query\"}}\n</tool_call>\n\n"
                        "For final answer:\n<answer>\n<verdict>SUPPORTED</verdict>\n<confidence>HIGH</confidence>\n"
                        "<reason>your reason</reason>\n<evidence>\n- evidence here\n</evidence>\n</answer>"
                    )
                    messages.append({"role": "user", "content": nudge})
                    trace += f"<SystemNudge>Format correction nudge sent</SystemNudge>\n"

                trace += "</Step>\n"

            except Exception as e:
                logger.error(f"Error in round {rounds}: {e}")
                trace += f"<e>{str(e)}</e>\n</Step>\n"
                errors.append('TOOL_EXECUTION')
                break

        if rounds >= max_rounds and final_verdict == "INCONCLUSIVE":
            trace += f"<SystemNote>Max rounds ({max_rounds}) reached</SystemNote>\n"

        trace += f"""</ReasoningTrace>
<FinalVerdict>{final_verdict}</FinalVerdict>
<ToolUsage>
<SemanticSearch>{tool_usage['semantic_search']}</SemanticSearch>
<PythonInterpreter>{tool_usage['python_interpreter']}</PythonInterpreter>
<WebSearch>{tool_usage['web_search']}</WebSearch>
</ToolUsage>
<Errors>{','.join(errors) if errors else 'None'}</Errors>
<Rounds>{rounds}</Rounds>
</Verification>"""

        return trace

    def verify_report(
        self,
        report_text: str,
        tools: Dict,
        ground_truth: Dict = None,
        use_tools: bool = True,
        experiment_config: Dict = None
    ) -> str:
        stock_provider = tools.get("stock_provider")
        earnings_date = tools.get("earnings_date")
        stock_summary = ""
        if stock_provider:
            stock_summary = stock_provider.get_dataframe_summary(earnings_date=earnings_date)

        has_tables = tools.get("has_tables", False)
        if has_tables:
            tables = tools.get("report_tables", [])
            if tables:
                stock_summary += "\n\n[Report Tables]\n" + "\n\n".join(tables)
        else:
            numbers = tools.get("inline_numbers", [])
            if numbers:
                lines = [f'- {item["value"]}: "{item["context"]}"' for item in numbers]
                stock_summary += "\n\n[Inline Numbers]\n" + "\n".join(lines)

        if experiment_config and not experiment_config.get('use_code_interpreter', True):
            if stock_provider and earnings_date:
                price_hint = self._generate_price_hints(stock_provider, earnings_date)
                if price_hint:
                    stock_summary += "\n\n" + price_hint

        logger.info("Extracting recommendations from report...")
        recommendations = self.extract_recommendations(report_text)

        if SystemConfig.EXTRACTION_COOLDOWN > 0:
            time.sleep(SystemConfig.EXTRACTION_COOLDOWN)

        xml_output = "<Recommendations>\n"

        for rec in recommendations:
            timeframe = rec['timeframe']
            recommendation = rec['recommendation']
            reason = rec['reason']

            logger.info(f"Verifying {timeframe}: {recommendation}")

            verification_trace = self.verify_recommendation(
                timeframe=timeframe,
                recommendation=recommendation,
                reason=reason,
                tools=tools,
                stock_summary=stock_summary,
                use_tools=use_tools,
                earnings_date=earnings_date,
                experiment_config=experiment_config,
            )

            xml_output += verification_trace + "\n\n"

            if SystemConfig.VERIFICATION_COOLDOWN > 0:
                time.sleep(SystemConfig.VERIFICATION_COOLDOWN)

        xml_output += "</Recommendations>"

        if ground_truth:
            xml_output += f"""

<GroundTruth>
<DayDecision>{ground_truth.get('decision_day', 'N/A')}</DayDecision>
<WeekDecision>{ground_truth.get('decision_week', 'N/A')}</WeekDecision>
<MonthDecision>{ground_truth.get('decision_month', 'N/A')}</MonthDecision>
<DayLabel>{ground_truth.get('label_day', 'N/A')}</DayLabel>
<WeekLabel>{ground_truth.get('label_week', 'N/A')}</WeekLabel>
<MonthLabel>{ground_truth.get('label_month', 'N/A')}</MonthLabel>
</GroundTruth>"""

        return xml_output

    def _generate_price_hints(self, stock_provider, earnings_date: str) -> str:
        """
        为没有 code interpreter 的实验生成历史价格提示
        只展示财报前的股价趋势，不包含未来数据
        """
        try:
            import pandas as pd
            anchor = pd.to_datetime(earnings_date)
            df = stock_provider.df

            historical = df[df['date'] < anchor]
            if historical.empty or len(historical) < 2:
                return ""

            latest_price = float(historical.iloc[-1]['close'])
            latest_date = historical.iloc[-1]['date'].strftime('%Y-%m-%d')

            lines = [f"[Historical Price Data (before earnings call {earnings_date})]"]
            lines.append(f"- Latest close before earnings: ${latest_price:.2f} ({latest_date})")

            if len(historical) >= 30:
                price_30d_ago = float(historical.iloc[-30]['close'])
                chg_30d = (latest_price - price_30d_ago) / price_30d_ago * 100
                lines.append(f"- 30-day trend before earnings: {chg_30d:+.2f}%")

            if len(historical) >= 7:
                price_7d_ago = float(historical.iloc[-7]['close'])
                chg_7d = (latest_price - price_7d_ago) / price_7d_ago * 100
                lines.append(f"- 7-day trend before earnings: {chg_7d:+.2f}%")

            if len(historical) >= 20:
                returns = historical['close'].pct_change().dropna().tail(20)
                volatility = float(returns.std() * 100)
                lines.append(f"- 20-day volatility: {volatility:.2f}%")

            return "\n".join(lines)

        except Exception as e:
            logger.warning(f"Failed to generate price hints: {e}")
            return ""

    def extract_report_sections(self, report_text: str) -> List[Dict]:
        recs = self.extract_recommendations(report_text)
        return [
            {
                'dimension': f"Recommendation_{r['timeframe']}",
                'content': r['reason'],
                'key_claims': [f"{r['timeframe']}: {r['recommendation']} - {r['reason']}"]
            }
            for r in recs
        ]

    def extract_atomic_claims(self, report_text: str, max_claims: int = 10, use_sliding_window: bool = True) -> List[str]:
        recs = self.extract_recommendations(report_text)
        return [f"{r['timeframe']}: {r['recommendation']} - {r['reason']}" for r in recs]

    def verify_section(self, dimension: str, content: str, key_claims: List[str], tools: Dict, use_tools: bool = True, reasoning_mode: str = "react") -> str:
        timeframe = "Week"
        if "Day" in dimension:
            timeframe = "Day"
        elif "Month" in dimension:
            timeframe = "Month"

        recommendation = "HOLD"
        reason = content[:500] if content else "Not specified"

        for claim in key_claims:
            claim_upper = claim.upper()
            if "BUY" in claim_upper:
                recommendation = "BUY"
                reason = claim
                break
            elif "SELL" in claim_upper:
                recommendation = "SELL"
                reason = claim
                break

        stock_provider = tools.get("stock_provider")
        earnings_date = tools.get("earnings_date")
        stock_summary = stock_provider.get_dataframe_summary(earnings_date=earnings_date) if stock_provider else ""

        return self.verify_recommendation(
            timeframe=timeframe,
            recommendation=recommendation,
            reason=reason,
            tools=tools,
            stock_summary=stock_summary,
            use_tools=use_tools,
            earnings_date=earnings_date,
        )


if __name__ == "__main__":
    test_report = """
    Based on our analysis:
    - Next Day: HOLD due to earnings uncertainty
    - Next Week: BUY - revenue beat by 15%
    - Next Month: BUY - strong growth outlook
    """

    from openai import OpenAI
    from config import APIConfig

    client = OpenAI(
        api_key=APIConfig.SILICONFLOW_API_KEY,
        base_url=APIConfig.SILICONFLOW_BASE_URL
    )

    agent = VerificationAgent(client, APIConfig.MODEL_NAME)

    print("Testing extraction...")
    recs = agent.extract_recommendations(test_report)
    for rec in recs:
        print(f"  {rec['timeframe']}: {rec['recommendation']}")
