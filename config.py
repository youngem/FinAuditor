import os


def _load_local_env(path: str = ".env") -> None:
    """Load simple KEY=VALUE pairs from .env if present, without extra deps."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_local_env()


def _split_env_list(name: str) -> list:
    """Read comma/semicolon separated environment variable values."""
    raw = os.getenv(name, "")
    return [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]


class APIConfig:

    # Do NOT hard-code API keys in source files. Configure these via environment
    # variables instead:
    #   SILICONFLOW_API_KEY=single key
    #   SILICONFLOW_API_KEYS=key1,key2,key3  (optional pool for multi-worker runs)
    #   SERPER_API_KEYS=key1,key2            (optional web search)
    SILICONFLOW_KEYS_POOL = _split_env_list("SILICONFLOW_API_KEYS")

    # Default key
    SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if SILICONFLOW_API_KEY and SILICONFLOW_API_KEY not in SILICONFLOW_KEYS_POOL:
        SILICONFLOW_KEYS_POOL = [SILICONFLOW_API_KEY] + SILICONFLOW_KEYS_POOL

    SILICONFLOW_BASE_URL = os.getenv(
        "SILICONFLOW_BASE_URL",
        "https://api.siliconflow.cn/v1",
    )
    MODEL_NAME = os.getenv("MODEL_NAME", "Pro/deepseek-ai/DeepSeek-V3")

    SERPER_API_KEYS = _split_env_list("SERPER_API_KEYS")
    SERPER_URL = os.getenv("SERPER_URL", "https://google.serper.dev/search")


class SystemConfig:
    """System Configuration"""
    # LLM 设置
    MAX_REASONING_STEPS = 15
    TEMPERATURE = 0.3
    MAX_TOKENS = 2048
    # rubrics评估每个维度有5-6个checklist项, 每项需要evidence+reason,
    # 输出较长, 需要更大的token上限
    RUBRICS_MAX_TOKENS = 4096
    # Rubrics evaluation modes:
    # - binary: original yes/no checklist scoring, mapped to 1-7
    # - weighted: each checklist item gets a 0-10 satisfaction score, then
    #   a weighted average is computed. Item weights default to 1.0 unless a
    #   checklist entry defines "weight".
    RUBRICS_EVAL_MODES = os.getenv("RUBRICS_EVAL_MODES", "binary,weighted")

    # 冷却时间(秒)
    EXTRACTION_COOLDOWN = 1.0
    VERIFICATION_COOLDOWN = 1.0
    REASONING_COOLDOWN = 1.0

    # 处理设置
    CHUNK_SIZE = 3000
    MAX_CLAIMS_PER_REPORT = 20
    VERIFICATION_MODE = "recommendations"

    # 路径
    CSV_PATH = "publicData.csv"
    ECTSUM_PATH = "ECTsum"
    STOCK_PATH = "stock_data_akshare"
    RESULTS_PATH = "results"
    CHECKPOINT_FILE = os.path.join(RESULTS_PATH, "experiment_checkpoint.json")

    # Ground Truth 映射
    DECISION_LABELS = {1: "BUY", 0: "HOLD", -1: "SELL"}
    DIRECTION_LABELS = {1: "UP", -1: "DOWN", 0: "FLAT"}

    # 验证阈值
    HOLD_THRESHOLD_PCT = 1.0

    # 季度结束到财报日期偏移量(近似)
    QUARTER_TO_EARNINGS_DAYS = 25


class PathConfig:

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    RESULTS_DIR = os.path.join(BASE_DIR, "results")

    @classmethod
    def ensure_directories(cls):

        os.makedirs(cls.RESULTS_DIR, exist_ok=True)
        os.makedirs(SystemConfig.RESULTS_PATH, exist_ok=True)


RUBRICS = {
    # 维度一: Clarity
    # 读者无需额外信息，能否快速准确地定位投资结论、关键财务数据及其分析解释
    "Clarity": {
        "description": (
            "Whether the reader can quickly and accurately locate the investment "
            "conclusion, key financial data, and their analytical explanations "
            "without requiring additional information."
        ),
        "total_questions": 6,
        "checklist": {
            "C1": {
                "question": (
                    "Does the report contain explicit investment direction words "
                    "(e.g., Buy / Sell / Hold, or equivalents such as 'recommend buying' / "
                    "'bullish' / 'recommend reducing')?"
                ),
                "guidance": (
                    "Vague expressions such as 'worth watching' or 'opportunities exist' "
                    "do NOT count as explicit direction words."
                ),
            },
            "C2": {
                "question": (
                    "Does the investment conclusion appear in a prominent position "
                    "(e.g., opening or closing paragraph) rather than buried in the "
                    "middle where the reader must search for it?"
                ),
                "guidance": (
                    "If the entire report lacks an explicit conclusion, both C1 and C2 "
                    "should be marked 'no'."
                ),
            },
            "C3": {
                "question": (
                    "Does the report mention at least 2 specific financial metrics "
                    "(Revenue, EPS, Gross Margin, Operating Income, Free Cash Flow, etc.) "
                    "AND provide analytical explanation for each, rather than merely "
                    "listing numbers?"
                ),
                "guidance": (
                    "Example YES: 'Revenue $5.2B, up 12% YoY, beating analyst estimates by 3%'. "
                    "Example NO: 'Revenue $5.2B' (number without explanation)."
                ),
            },
            "C4": {
                "question": (
                    "Does the report have any form of content division (paragraph breaks / "
                    "sub-headings / numbered sections / bullet points) rather than a "
                    "continuous unstructured text block?"
                ),
                "guidance": (
                    "Whether or not the report contains tables does NOT affect this item; "
                    "mere line breaks do not count as meaningful content division."
                ),
            },
            "C5": {
                "question": (
                    "Does each content block focus on a single topic (performance analysis / "
                    "risk / outlook, etc.) rather than mixing unrelated topics in the "
                    "same paragraph?"
                ),
                "guidance": (
                    "If the report is short (<300 words) and logically clear, this item "
                    "can be marked 'yes'."
                ),
            },
            "C6": {
                "question": (
                    "(Only for reports containing tables) Do tables have clear column "
                    "headers and row labels so that values can be understood independently "
                    "without relying on surrounding text? If the report has NO tables, "
                    "this item is automatically 'yes' (no penalty for absence of tables)."
                ),
                "guidance": (
                    "If a table exists but lacks column labels (only numbers) -> 'no'."
                ),
            },
        },
        "score_formula": "score = round(1 + (C_yes / 6) * 6)",
    },

    # -------------------------------------------------------------------------
    # 维度二: Logic
    # 从财务数据到投资结论的推理链是否完整、方向一致、内部无矛盾
    # -------------------------------------------------------------------------
    "Logic": {
        "description": (
            "Whether the reasoning chain from financial data to investment conclusion "
            "is complete, directionally consistent, and internally non-contradictory."
        ),
        "total_questions": 5,
        "checklist": {
            "L1": {
                "question": (
                    "Is the investment conclusion supported by at least one specific "
                    "financial data point or event, rather than mere assertion (e.g., "
                    "'fundamentals are solid, therefore recommend buying' with no data)?"
                ),
                "guidance": (
                    "Example YES: 'Revenue beat expectations by 15%, therefore recommend BUY'. "
                    "Example NO: 'Strong company performance, recommend BUY'."
                ),
            },
            "L2": {
                "question": (
                    "Does the report cover both positive information (highlights / "
                    "opportunities) AND negative information (risks / challenges), "
                    "rather than presenting only one side?"
                ),
                "guidance": (
                    "Per CFA Institute Suitability requirements, investment advice must "
                    "include risk disclosure; a report presenting only positives does not "
                    "meet balanced analysis standards."
                ),
            },
            "L3": {
                "question": (
                    "Are numerical relationships internally consistent? If the report "
                    "mentions two potentially contradictory metrics (e.g., gross margin "
                    "improvement but significant net income decline), does it provide "
                    "an explanation? If no such contradiction exists, this item is "
                    "automatically 'yes'."
                ),
                "guidance": (
                    "This item checks 'whether contradictions are explained when they "
                    "appear', not 'whether contradictions exist'."
                ),
            },
            "L4": {
                "question": (
                    "Does the report cite or analyze management guidance or forward-looking "
                    "statements (e.g., next-quarter revenue guidance, annual outlook, "
                    "capital expenditure plans)?"
                ),
                "guidance": (
                    "One of the core values of earnings calls is forward-looking "
                    "information; its absence indicates the report failed to fully "
                    "extract the most critical content from the original transcript."
                ),
            },
            "L5": {
                "question": (
                    "Is the conclusion direction generally consistent with the data "
                    "direction presented? (e.g., if multiple core metrics deteriorate, "
                    "the conclusion should not be a strong BUY without any explanation)"
                ),
                "guidance": (
                    "If the conclusion contradicts data direction but provides reasonable "
                    "explanation (e.g., short-term decline but long-term thesis intact), "
                    "this can still be 'yes'; only mark 'no' for outright contradiction "
                    "without explanation."
                ),
            },
        },
        "score_formula": "score = round(1 + (L_yes / 5) * 6)",
    },

    # -------------------------------------------------------------------------
    # 维度三: Persuasiveness
    # 报告是否能令读者对投资建议产生足够信心，愿意据此采取行动
    # -------------------------------------------------------------------------
    "Persuasiveness": {
        "description": (
            "Whether the report can instill sufficient confidence in the reader "
            "regarding the investment recommendation, making them willing to act on it."
        ),
        "total_questions": 5,
        "checklist": {
            "P1": {
                "question": (
                    "Does the report use specific numbers or percentages rather than "
                    "only vague qualitative words?"
                ),
                "guidance": (
                    "Example YES: 'Revenue grew 12% YoY, beating expectations by $0.3B'. "
                    "Example NO: 'Revenue grew well, exceeding market expectations'."
                ),
            },
            "P2": {
                "question": (
                    "Does the report explicitly provide a time window for the investment "
                    "recommendation (e.g., 'within the next month', 'next quarter', "
                    "'next 12 months') rather than having the time dimension completely absent?"
                ),
                "guidance": (
                    "The Earnings2Insights framework designed day / week / month as three "
                    "evaluation horizons, which itself indicates that a time window is a "
                    "necessary component of investment advice."
                ),
            },
            "P3": {
                "question": (
                    "Does the report mention and positively address major risk factors "
                    "(identifying risks and explaining how they are considered), rather "
                    "than completely avoiding them or dismissing them with a single "
                    "'risks exist' statement?"
                ),
                "guidance": (
                    "Per FINRA Rule 2111, 'risks must be disclosed'."
                ),
            },
            "P4": {
                "question": (
                    "For forward-looking judgments, does the report state the underlying "
                    "conditions or assumptions (e.g., 'assuming stable macro environment', "
                    "'based on management guidance being met') rather than making "
                    "unconditional assertions?"
                ),
                "guidance": (
                    "Per CFA Institute requirements, forward-looking statements must "
                    "declare their assumptions."
                ),
            },
            "P5": {
                "question": (
                    "Is the overall tone professional and objective, rather than filled "
                    "with emotional expressions unsupported by data (e.g., 'this company "
                    "is very exciting', 'strongly recommend')?"
                ),
                "guidance": (
                    "Emotional words paired with specific data can still be marked 'yes'."
                ),
            },
        },
        "score_formula": "score = round(1 + (P_yes / 5) * 6)",
    },

    # -------------------------------------------------------------------------
    # 维度四: Readability
    # 读者阅读时的体验质量，涵盖语言流畅度、信息密度适当性和内容组织
    # -------------------------------------------------------------------------
    "Readability": {
        "description": (
            "Quality of the reading experience, covering language fluency, "
            "appropriate information density, and content organization."
        ),
        "total_questions": 5,
        "checklist": {
            "R1": {
                "question": (
                    "Does the report avoid extremely long sentences? (Standard: a single "
                    "sentence exceeding 60 words with 3+ levels of nested clauses is "
                    "considered extreme; such sentences should rarely appear)"
                ),
                "guidance": (
                    "Evaluator judges whether there are sentences that 'need to be "
                    "re-read multiple times to understand'."
                ),
            },
            "R2": {
                "question": (
                    "Is the overall report length within a reasonable range? "
                    "Below 100 words: severely insufficient -> no. "
                    "Above 3000 words with no structural division: information density "
                    "too high to digest -> no. Otherwise: yes."
                ),
                "guidance": (
                    "Long reports with structural divisions (sub-headings / paragraphs / "
                    "tables) can be marked 'yes', as structure alleviates the reading "
                    "burden of length."
                ),
            },
            "R3": {
                "question": (
                    "Does the report avoid obvious redundancy (the same data or "
                    "viewpoint appearing more than 2 times)?"
                ),
                "guidance": (
                    "Reasonable restatement for emphasis (e.g., restating core thesis "
                    "in the conclusion paragraph) is not considered redundancy."
                ),
            },
            "R4": {
                "question": (
                    "Can the financial terminology used in the report (EBITDA, YoY, QoQ, "
                    "margin, guidance, etc.) be basically understood in context, rather "
                    "than being piled up as unexplained professional abbreviations?"
                ),
                "guidance": (
                    "In professional investment reports, YoY / QoQ need no explanation "
                    "as industry common knowledge; but EBITDA, FCF, etc., if appearing "
                    "for the first time without contextual support, are unreadable."
                ),
            },
            "R5": {
                "question": (
                    "Can the reader understand the main logic of the report in a single "
                    "linear reading, without needing to flip back and forth to piece "
                    "together the reasoning chain? (Overall fluency)"
                ),
                "guidance": (
                    "This is a comprehensive judgment of R1-R4. If R1-R4 are all 'yes', "
                    "this item is usually also 'yes'."
                ),
            },
        },
        "score_formula": "score = round(1 + (R_yes / 5) * 6)",
    },

    # -------------------------------------------------------------------------
    # 维度五: Usefulness
    # 报告对读者做出实际投资决策(Buy/Sell/Hold)的直接帮助程度
    # -------------------------------------------------------------------------
    "Usefulness": {
        "description": (
            "The degree to which the report directly helps the reader make actual "
            "investment decisions (Buy / Sell / Hold)."
        ),
        "total_questions": 5,
        "checklist": {
            "U1": {
                "question": (
                    "After reading the report, can the reader clearly determine the "
                    "recommendation direction, rather than finishing the report still "
                    "feeling vague or conflicted?"
                ),
                "guidance": (
                    "This is the baseline of usefulness: a report that cannot form "
                    "a clear conclusion provides zero contribution to decision-making."
                ),
            },
            "U2": {
                "question": (
                    "Does the report cover the core financial performance of this "
                    "earnings call (this quarter's revenue, profit actual results, "
                    "and comparison with market expectations)?"
                ),
                "guidance": (
                    "The primary value of an ECC report is conveying financial results; "
                    "missing this indicates the report failed to extract the most "
                    "critical information from the source material."
                ),
            },
            "U3": {
                "question": (
                    "Does the report contain analysis of the company's future business "
                    "direction (next-quarter guidance, annual outlook, strategic "
                    "adjustments, new products/market plans, etc.)?"
                ),
                "guidance": (
                    "A report without forward-looking content can only reflect the past "
                    "and cannot support future-oriented investment decisions."
                ),
            },
            "U4": {
                "question": (
                    "Does the report identify and explain the main risks currently "
                    "affecting the stock's investment value (at least one specific risk, "
                    "not empty phrases like 'certain risks exist')?"
                ),
                "guidance": (
                    "Example YES: 'Rising macro interest rates will compress the company's "
                    "financing capacity'. "
                    "Example NO: 'The company faces certain market risks'."
                ),
            },
            "U5": {
                "question": (
                    "Is the report information specific to this company and this quarter, "
                    "rather than filled with generic descriptions applicable to any "
                    "company (e.g., boilerplate like 'the company will continue to strive "
                    "to create shareholder value')?"
                ),
                "guidance": (
                    "Only penalize when boilerplate density exceeds 20% of the full text; "
                    "a small amount of transitional phrases is normal."
                ),
            },
        },
        "score_formula": "score = round(1 + (U_yes / 5) * 6)",
    },
}

# Rubrics 评估流程说明
RUBRICS_EVALUATION_PROTOCOL = (
    "For each checklist question, the evaluator must complete three steps:\n"
    "1. Find direct evidence from the report text (quote original text, 10-30 words)\n"
    "2. Answer yes / no based on evidence\n"
    "3. Provide a one-sentence justification\n\n"
    "Output format: ITEM [ID] | ANSWER: [yes/no] | EVIDENCE: [quote] | REASON: [justification]\n"
    "Do NOT answer based on inference or common sense; textual evidence is required.\n"
    "If no relevant information can be found in the text, write 'No relevant text found' "
    "as evidence and default to 'no'."
)

# 汇总计算公式
RUBRICS_SCORE_FORMULA = (
    "C_score = round(1 + (C_yes / 6) * 6)  # 6 questions\n"
    "L_score = round(1 + (L_yes / 5) * 6)  # 5 questions\n"
    "P_score = round(1 + (P_yes / 5) * 6)  # 5 questions\n"
    "R_score = round(1 + (R_yes / 5) * 6)  # 5 questions\n"
    "U_score = round(1 + (U_yes / 5) * 6)  # 5 questions\n"
    "Overall = mean([C_score, L_score, P_score, R_score, U_score])\n"
    "All scores range 1-7, consistent with Earnings2Insights human annotation scale, "
    "allowing direct calculation of Pearson / Spearman correlation with human scores."
)

EXPERIMENTS = {
    "fincritic_full": {
        "id": "fincritic_full",
        "label": "FinCritic (Full System)",
        "use_tools": True,
        "use_semantic_search": True,
        "use_code_interpreter": True,
        "use_web_search": True,
        "reasoning_mode": "react",
        "include_tables": True,
        "description": "Full system with all tools enabled",
    },
    "ablation_zeroshot": {
        "id": "ablation_zeroshot",
        "label": "Zero-Shot",
        "use_tools": False,
        "use_semantic_search": False,
        "use_code_interpreter": False,
        "use_web_search": False,
        "reasoning_mode": "zeroshot",
        "include_tables": True,
        "description": "Direct verdict without reasoning steps",
    },
     "baseline_direct_scoring": {
        "id": "baseline_direct_scoring",
        "label": "Direct LLM Scoring",
        "use_tools": False,
        "reasoning_mode": "direct",
        "include_tables": True,
        "description": "LLM directly scores 1-7 without checklist",
    },
    "fincritic_full_rubrics": {
        "id": "fincritic_full_rubrics",
        "label": "FinCritic (Full + Rubrics)",
        "description": "Full system with rubrics evaluation",
        "use_tools": True,
        "include_tables": True,
        "use_code_interpreter": True,
        "use_web_search": True,
        "reasoning_mode": "react",
    },
    "ablation_wo_ws": {
        "id": "ablation_wo_ws",
        "label": "w/o Web Search",
        "use_tools": True,
        "use_semantic_search": True,
        "use_code_interpreter": True,
        "use_web_search": False,
        "reasoning_mode": "react",
        "include_tables": True,
        "description": "Full minus web search",
    },
    "ablation_wo_ss": {
        "id": "ablation_wo_ss",
        "label": "w/o Semantic Search",
        "use_tools": True,
        "use_semantic_search": False,
        "use_code_interpreter": True,
        "use_web_search": True,
        "reasoning_mode": "react",
        "include_tables": True,
        "description": "Full minus semantic search",
    },
    "ablation_wo_react": {
        "id": "ablation_wo_react",
        "label": "w/o ReAct",
        "use_tools": True,
        "use_semantic_search": True,
        "use_code_interpreter": True,
        "use_web_search": True,
        "reasoning_mode": "direct",
        "include_tables": True,
        "description": "All tools but direct reasoning only",
    },
    "ablation_wo_ci": {
        "id": "ablation_wo_ci",
        "label": "w/o Code Interpreter",
        "use_tools": True,
        "use_semantic_search": True,
        "use_code_interpreter": False,
        "use_web_search": True,
        "reasoning_mode": "react",
        "include_tables": True,
        "description": "Full minus code interpreter",
    },
    "ablation_wo_all_tools": {
        "id": "ablation_wo_all_tools",
        "label": "w/o All Tools",
        "use_tools": False,
        "use_semantic_search": False,
        "use_code_interpreter": False,
        "use_web_search": False,
        "reasoning_mode": "react",
        "include_tables": True,
        "description": "ReAct reasoning but no tools",
    }
}

DATASET_CONFIGS = {
    "earnings2insights": {
        "name": "Earnings2Insights",
        "csv_path": "publicData.csv",
        "ectsum_path": "ECTsum",
        "stock_path": "stock_data_akshare",
        # CSV 列映射
        "column_mapping": {
            "doc_id": "doc_id",
            "company_name": "company_name",
            "report_text": "generated_report",
            "decision_day": "financial_decision_day",
            "decision_week": "financial_decision_week",
            "decision_month": "financial_decision_month",
            "label_day": "day_label",
            "label_week": "week_label",
            "label_month": "month_label",
            "clarity": "Clarity",
            "logic": "Logic",
            "persuasiveness": "Persuasiveness",
            "readability": "Readability",
            "usefulness": "Usefulness",
        },
    },

}
