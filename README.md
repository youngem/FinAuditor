# FinAuditor

FinAuditor is an LLM-based financial report evaluation framework. It evaluates
investment reports from two perspectives:

1. **Investment recommendation verification**
   - Extracts Buy / Sell / Hold recommendations from a generated report.
   - Uses tools such as transcript semantic search, local stock-price analysis,
     Python code execution, and optional web search.
   - Produces XML traces for later analysis.

2. **Rubrics-based report quality evaluation**
   - Compares report quality against human evaluation dimensions:
     - `Clarity`
     - `Logic`
     - `Persuasiveness`
     - `Readability`
     - `Usefulness`
   - Supports two rubrics modes:
     - `binary`: each checklist item is judged as `yes / no`, then mapped to a
       1-7 dimension score.
     - `weighted`: each checklist item receives a 0-10 satisfaction score, then
       the weighted average is converted back to a final 1-7 dimension score so
       it can be compared directly with human 1-7 scores.

---

## 1. Project Structure

Typical project layout:

```text
fincritic_clean/
  main.py                    # Main verification + rubrics experiment runner
  runrubrics.py              # Rubrics-only experiment runner
  rubrics_evaluator.py       # Binary and weighted rubrics evaluator
  verification_agent.py      # ReAct-style recommendation verification agent
  data_loader.py             # Aligns reports, transcripts, and stock data
  stock_analyzer.py          # Local stock data provider and code interpreter
  semantic_search.py         # Transcript semantic search
  serper_search.py           # Optional Serper web search wrapper
  evaluate_metrics.py        # Experiment metric evaluation
  rubrics_analysis.py        # Rubrics-vs-human analysis
  oldrank.py                 # Team ranking analysis
  config.py                  # Experiment, dataset, and rubric definitions
  requirements.txt
  .env.example               # Environment variable template

  publicData.csv             # Main report metadata and human scores
  ECTsum/                    # Earnings call transcripts
  stock_data_akshare/        # Local stock price CSV files
  results/                   # Generated experiment outputs
```

Large data and result files are intentionally excluded from Git by `.gitignore`
where appropriate. Do **not** commit `.env` or private API keys.

---

## 2. Installation

Create and activate a Python environment.

### Windows PowerShell

```powershell
cd 
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If you already have an environment with the dependencies installed, you can skip
the virtual environment step.

---

## 3. API Key and Model Configuration

Copy the example environment file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Edit `.env`.



### Using another OpenAI-compatible model provider

This project uses the OpenAI Python client with a configurable `base_url`.
To use another OpenAI-compatible endpoint, change:

```text
SILICONFLOW_BASE_URL=https://your-provider-compatible-endpoint/v1
MODEL_NAME=your-model-name
SILICONFLOW_API_KEY=your-provider-api-key
SILICONFLOW_API_KEYS=your-provider-api-key
```

The environment variable names still use `SILICONFLOW_*` for historical reasons,
but they can point to any OpenAI-compatible API provider.

### Optional web search

Web search is only needed for experiments using `use_web_search=True`.

If you want to enable Serper:

```text
SERPER_API_KEYS=your_serper_key
```

Rubrics-only experiments do not require Serper.

---

## 4. Data Requirements

The default dataset is configured in `config.py`:

```python
DATASET_CONFIGS = {
    "earnings2insights": {
        "csv_path": "publicData.csv",
        "ectsum_path": "ECTsum",
        "stock_path": "stock_data_akshare",
    }
}
```

The project expects:

```text
publicData.csv
ECTsum/
stock_data_akshare/
```

Important columns in `publicData.csv` include:

```text
doc_id
company_name
generated_report
financial_decision_day
financial_decision_week
financial_decision_month
day_label
week_label
month_label
Clarity
Logic
Persuasiveness
Readability
Usefulness
```

The five human quality dimensions are:

```text
Clarity
Logic
Persuasiveness
Readability
Usefulness
```

Rubrics analysis compares system-generated scores against these five human
scores.

---
