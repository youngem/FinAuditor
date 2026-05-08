# FinCritic

FinCritic is an LLM-based financial report evaluation framework. It evaluates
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
cd C:\Users\YOUR_NAME\Desktop\fincritic_clean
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

Example for a SiliconFlow-compatible model:

```text
SILICONFLOW_API_KEY=your_api_key_here
SILICONFLOW_API_KEYS=your_api_key_here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
MODEL_NAME=Pro/deepseek-ai/DeepSeek-V3
RUBRICS_EVAL_MODES=binary,weighted

SERPER_API_KEYS=
SERPER_URL=https://google.serper.dev/search
```

### Multiple API keys

For parallel runs, you can provide multiple keys:

```text
SILICONFLOW_API_KEYS=key1,key2,key3
```

Worker `0` uses key index `0`, worker `1` uses key index `1`, and so on.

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

## 5. Quick Sanity Checks

List available experiments:

```powershell
python main.py --list-experiments
```

Check that API keys are loaded:

```powershell
python -c "from config import APIConfig; print(len(APIConfig.SILICONFLOW_KEYS_POOL), APIConfig.MODEL_NAME)"
```

Run Python syntax check:

```powershell
python -m py_compile main.py runrubrics.py rubrics_evaluator.py
```

---

## 6. Running Rubrics-Only Experiments

Rubrics-only mode reads the full `generated_report` text from `publicData.csv`
and evaluates the five quality dimensions.

### Run both rubrics modes

This runs:

- `binary`: yes/no checklist, final 1-7 score
- `weighted`: item-level 0-10 score, final 1-7 dimension score

```powershell
python runrubrics.py --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### Run only weighted rubrics

```powershell
python runrubrics.py --rubrics-modes weighted --results-dir results/rubrics_weighted
```

### Run only binary rubrics

```powershell
python runrubrics.py --rubrics-modes binary --results-dir results/rubrics_binary
```

### Test on a small subset

```powershell
python runrubrics.py --max-items 10 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### Overwrite existing outputs

By default, existing XML files are skipped. To rerun:

```powershell
python runrubrics.py --max-items 10 --overwrite --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

---

## 7. Parallel Rubrics Runs with Multiple Keys

If `.env` contains three keys:

```text
SILICONFLOW_API_KEYS=key1,key2,key3
```

open three PowerShell windows and run:

### Worker 0

```powershell
cd C:\Users\YOUR_NAME\Desktop\fincritic_clean
python runrubrics.py --worker-id 0 --num-workers 3 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### Worker 1

```powershell
cd C:\Users\YOUR_NAME\Desktop\fincritic_clean
python runrubrics.py --worker-id 1 --num-workers 3 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### Worker 2

```powershell
cd C:\Users\YOUR_NAME\Desktop\fincritic_clean
python runrubrics.py --worker-id 2 --num-workers 3 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

The reports are sharded by:

```python
global_idx % num_workers == worker_id
```

so the workers do not process the same subset.

---

## 8. Rubrics Output Format

Each report produces one XML file.

### Binary rubrics

```xml
<RubricsEvaluation mode="binary">
  <Dimension name="Clarity" score="6">
    <YesCount>4/5</YesCount>
    <Item id="C1" answer="yes">
      <Evidence><![CDATA[...]]></Evidence>
      <Reason><![CDATA[...]]></Reason>
    </Item>
  </Dimension>
  <Scores>
    <Clarity>6</Clarity>
    <Overall>5.8</Overall>
  </Scores>
</RubricsEvaluation>
```

### Weighted rubrics

Each checklist item is scored from 0 to 10:

```xml
<Item id="C1" score10="8.0" weight="1.0">
```

Each dimension is converted back to a final 1-7 score:

```xml
<WeightedRubricsEvaluation item_max_score="10" dimension_score_scale="1-7" aggregation="weighted_mean">
  <Dimension name="Clarity" score="5.55" score10="7.58" score7_equivalent="5.55" total_weight="6.0">
  ...
  </Dimension>
</WeightedRubricsEvaluation>
```

The conversion formula is:

```python
score7 = 1 + (score10 / 10) * 6
```

So:

```text
0/10  -> 1/7
5/10  -> 4/7
10/10 -> 7/7
```

---

## 9. Rubrics Analysis Against Human Scores

After running rubrics experiments, compare system scores against human scores.

### Recommended: weighted rubrics final 1-7 scores

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted7 --save-csv
```

This compares:

```text
system weighted Clarity        vs human Clarity
system weighted Logic          vs human Logic
system weighted Persuasiveness vs human Persuasiveness
system weighted Readability    vs human Readability
system weighted Usefulness     vs human Usefulness
```

### Binary rubrics 1-7 scores

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode binary --save-csv
```

### Intermediate weighted 0-10 scores

This is not recommended for direct comparison with 1-7 human scores, but can be
used for diagnostics:

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted10 --save-csv
```

Metrics printed by `rubrics_analysis.py` include:

```text
Pearson_r
Spearman_r
MAE
RMSE
Bias(Sys-Human)
Within1
```

---

## 10. Running the Full FinCritic Verification System

In the recommended workflow, `main.py` is used for recommendation verification
only. Rubrics are run separately with `runrubrics.py`, so the commands below use
`--skip-rubrics`.

### Test run

```powershell
python main.py --test --experiment fincritic_full --skip-rubrics
```

### Run a specific experiment

```powershell
python main.py --experiment fincritic_full --skip-rubrics
```

### Run 10 reports

```powershell
python main.py --max-items 10 --experiment fincritic_full --skip-rubrics
```

### Parallel full-system run

For three workers:

```powershell
python main.py --worker-id 0 --num-workers 3 --experiment fincritic_full --skip-rubrics
python main.py --worker-id 1 --num-workers 3 --experiment fincritic_full --skip-rubrics
python main.py --worker-id 2 --num-workers 3 --experiment fincritic_full --skip-rubrics
```

---

## 11. Evaluation Scripts

### General experiment metrics

```powershell
python evaluate_metrics.py
```

### Team ranking analysis

```powershell
python oldrank.py --results-dir results --csv-path publicData.csv
```

or simply:

```powershell
python oldrank.py
```

### Team ranking table evaluation

```powershell
python team_ranking_eval.py --results-dir results --csv-path publicData.csv
```

---

## 12. Customizing Rubrics Weights

By default, every checklist item has weight `1.0`.

To make an item more important, edit `config.py`:

```python
"C1": {
    "question": "...",
    "guidance": "...",
    "weight": 2.0,
},
```

The weighted mode computes:

```python
weighted_score10 = sum(item_score10 * weight) / sum(weight)
score7 = 1 + (weighted_score10 / 10) * 6
```

---

## 13. Notes for GitHub Users

Before pushing to GitHub:

1. Do not commit `.env`.
2. Do not hard-code API keys in `config.py`.
3. Check `git status` before committing.
4. Consider excluding large generated outputs and local datasets.

Recommended `.gitignore` already excludes:

```text
.env
__pycache__/
.idea/
results/
re/results/
```

If you want to publish a fully reproducible benchmark, document where the data
files should be downloaded from and place them under the expected paths:

```text
publicData.csv
ECTsum/
stock_data_akshare/
```

---

## 14. Common Commands

This section provides copy-paste commands. Other users usually only need to
change `.env`:

```text
SILICONFLOW_API_KEY=their_api_key
SILICONFLOW_API_KEYS=their_api_key
SILICONFLOW_BASE_URL=their_openai_compatible_base_url
MODEL_NAME=their_model_name
```

All commands below assume the current directory is the project root:

```powershell
cd C:\Users\YOUR_NAME\Desktop\fincritic_clean
```

### 14.1 One-time setup commands

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

After editing `.env`, check the model and key count:

```powershell
python -c "from config import APIConfig; print('keys=', len(APIConfig.SILICONFLOW_KEYS_POOL)); print('model=', APIConfig.MODEL_NAME); print('base_url=', APIConfig.SILICONFLOW_BASE_URL)"
```

List all registered experiments:

```powershell
python main.py --list-experiments
```

### 14.2 Rubrics-only experiments

Run both rubrics methods on the full dataset:

```powershell
python runrubrics.py --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

Run both rubrics methods on only 10 reports:

```powershell
python runrubrics.py --max-items 10 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

Run only the old binary yes/no rubrics:

```powershell
python runrubrics.py --rubrics-modes binary --results-dir results/rubrics_binary
```

Run only the new weighted 0-10 item scoring rubrics:

```powershell
python runrubrics.py --rubrics-modes weighted --results-dir results/rubrics_weighted
```

Run weighted rubrics on 10 reports:

```powershell
python runrubrics.py --max-items 10 --rubrics-modes weighted --results-dir results/rubrics_weighted
```

Overwrite existing rubrics outputs:

```powershell
python runrubrics.py --overwrite --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### 14.3 Rubrics-only experiments with 3 parallel workers

Open three PowerShell windows and run one command per window.

Worker 0:

```powershell
python runrubrics.py --worker-id 0 --num-workers 3 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

Worker 1:

```powershell
python runrubrics.py --worker-id 1 --num-workers 3 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

Worker 2:

```powershell
python runrubrics.py --worker-id 2 --num-workers 3 --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### 14.4 Analyze rubrics against human scores

Analyze new weighted rubrics. This is the recommended comparison because item
scores are 0-10 but final dimension scores are converted to 1-7:

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted7 --save-csv
```

Analyze old binary rubrics:

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode binary --save-csv
```

Analyze intermediate 0-10 weighted scores. This is only for diagnostics, because
human scores are 1-7:

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted10 --save-csv
```

### 14.5 Main FinCritic verification experiments without rubrics

In this workflow, `main.py` is used only for recommendation verification and
ablation experiments. Rubrics are run separately with `runrubrics.py`.

Therefore, every command in this section includes:

```powershell
--skip-rubrics
```

Test the full system on 2 reports:

```powershell
python main.py --test --experiment fincritic_full --skip-rubrics
```

Run the full system on 10 reports:

```powershell
python main.py --max-items 10 --experiment fincritic_full --skip-rubrics
```

Run the full system on all reports:

```powershell
python main.py --experiment fincritic_full --skip-rubrics
```

### 14.6 Full system and current ablation experiments

The current experiment list is defined in `config.py` under `EXPERIMENTS`.
At the time of this README, the active verification experiments are:

```text
fincritic_full
ablation_zeroshot
ablation_wo_ws
ablation_wo_ss
ablation_wo_react
ablation_wo_ci
ablation_wo_all_tools
```

There is also one direct scoring baseline:

```text
baseline_direct_scoring
```

And one legacy/backward-compatible experiment id:

```text
fincritic_full_rubrics
```

Recommended workflow: use `main.py` for verification experiments with
`--skip-rubrics`, and use `runrubrics.py` for rubrics separately. Therefore the
commands below do **not** run rubrics.

#### Full system: all tools + ReAct

```powershell
python main.py --experiment fincritic_full --skip-rubrics
```

#### Ablation: zero-shot direct verdict

```powershell
python main.py --experiment ablation_zeroshot --skip-rubrics
```

#### Ablation: without web search

```powershell
python main.py --experiment ablation_wo_ws --skip-rubrics
```

#### Ablation: without semantic search

```powershell
python main.py --experiment ablation_wo_ss --skip-rubrics
```

#### Ablation: without ReAct

```powershell
python main.py --experiment ablation_wo_react --skip-rubrics
```

#### Ablation: without code interpreter

```powershell
python main.py --experiment ablation_wo_ci --skip-rubrics
```

#### Ablation: without all tools

```powershell
python main.py --experiment ablation_wo_all_tools --skip-rubrics
```

#### Baseline: direct LLM quality scoring

This is not a verification ablation. It asks the LLM to directly score report
quality without checklist reasoning.

```powershell
python main.py --experiment baseline_direct_scoring --skip-rubrics
```

#### Legacy experiment id: full system plus rubrics

This experiment id still exists in `config.py`:

```text
fincritic_full_rubrics
```

Do **not** use it in the recommended workflow, because rubrics are intended to be
run separately. Prefer:

```powershell
python main.py --experiment fincritic_full --skip-rubrics
python runrubrics.py --rubrics-modes binary,weighted --results-dir results/rubrics_dual
```

### 14.7 Quick 10-report versions of every current experiment

Use these commands to quickly test another model before launching the full run.

```powershell
python main.py --max-items 10 --experiment fincritic_full --skip-rubrics
python main.py --max-items 10 --experiment ablation_zeroshot --skip-rubrics
python main.py --max-items 10 --experiment ablation_wo_ws --skip-rubrics
python main.py --max-items 10 --experiment ablation_wo_ss --skip-rubrics
python main.py --max-items 10 --experiment ablation_wo_react --skip-rubrics
python main.py --max-items 10 --experiment ablation_wo_ci --skip-rubrics
python main.py --max-items 10 --experiment ablation_wo_all_tools --skip-rubrics
python main.py --max-items 10 --experiment baseline_direct_scoring --skip-rubrics
```

### 14.8 Run multiple verification experiments in one command

The `--experiment` flag can be repeated. This also skips rubrics.

Quick 10-report comparison of all current verification experiments:

```powershell
python main.py --max-items 10 --experiment fincritic_full --experiment ablation_zeroshot --experiment ablation_wo_ws --experiment ablation_wo_ss --experiment ablation_wo_react --experiment ablation_wo_ci --experiment ablation_wo_all_tools --skip-rubrics
```

Run all current verification experiments on the full dataset:

```powershell
python main.py --experiment fincritic_full --experiment ablation_zeroshot --experiment ablation_wo_ws --experiment ablation_wo_ss --experiment ablation_wo_react --experiment ablation_wo_ci --experiment ablation_wo_all_tools --skip-rubrics
```

Run full system plus the direct scoring baseline:

```powershell
python main.py --experiment fincritic_full --experiment baseline_direct_scoring --skip-rubrics
```

### 14.9 Current verification experiments with 3 parallel workers

Open three PowerShell windows. Example for the full system:

Worker 0:

```powershell
python main.py --worker-id 0 --num-workers 3 --experiment fincritic_full --skip-rubrics
```

Worker 1:

```powershell
python main.py --worker-id 1 --num-workers 3 --experiment fincritic_full --skip-rubrics
```

Worker 2:

```powershell
python main.py --worker-id 2 --num-workers 3 --experiment fincritic_full --skip-rubrics
```

For any ablation, replace `fincritic_full` with the experiment id. For example,
without web search:

```powershell
python main.py --worker-id 0 --num-workers 3 --experiment ablation_wo_ws --skip-rubrics
python main.py --worker-id 1 --num-workers 3 --experiment ablation_wo_ws --skip-rubrics
python main.py --worker-id 2 --num-workers 3 --experiment ablation_wo_ws --skip-rubrics
```

Use the same three-worker pattern with any of the current experiment ids:

```text
fincritic_full
ablation_zeroshot
ablation_wo_ws
ablation_wo_ss
ablation_wo_react
ablation_wo_ci
ablation_wo_all_tools
baseline_direct_scoring
```

### 14.10 Evaluate generated verification results

After running main experiments:

```powershell
python evaluate_metrics.py
```

Paper-ready team ranking analysis for main results. This reports `Spearman↑`,
`Pearson`, `Kendall Tau`, and rank `MSE`, and uses the paper label
`LLM-as-Judge (GPT-4.1)` for the baseline automatic evaluator:

```powershell
python oldrank.py --results-dir results --csv-path publicData.csv
```

If your full-system outputs are under the default experiment folder, use:

```powershell
python oldrank.py --results-dir results/fincritic_full --csv-path publicData.csv
```

Team-level ablation table for Table 4. This table reports only `Acc. vs Human`
and `Coverage` for each team plus an `Overall` row. It intentionally excludes
`vs Actual` and custom QF-gap metrics:

```powershell
python ablation_table.py --results-root results --csv-path publicData.csv --output team_ablation_table.csv
```

### 14.11 Suggested workflow for new users

If a user only wants to test the code with another model, use:

```powershell
python runrubrics.py --max-items 3 --rubrics-modes weighted --results-dir results/test_weighted
python rubrics_analysis.py --results-dir results/test_weighted --mode weighted7
```

If that works, run the full rubrics experiment:

```powershell
python runrubrics.py --rubrics-modes binary,weighted --results-dir results/rubrics_dual
python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted7 --save-csv
python rubrics_analysis.py --results-dir results/rubrics_dual --mode binary --save-csv
```

If a user wants to run the verification system:

```powershell
python main.py --max-items 3 --experiment fincritic_full --skip-rubrics
python main.py --experiment fincritic_full --skip-rubrics
python evaluate_metrics.py
```

---

## 15. Troubleshooting

### `No SiliconFlow API key configured`

Create `.env` from `.env.example` and fill in your key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Then verify:

```powershell
python -c "from config import APIConfig; print(len(APIConfig.SILICONFLOW_KEYS_POOL))"
```

### Existing XML files are skipped

Use:

```powershell
python runrubrics.py --overwrite ...
```

or write to a new output directory:

```powershell
python runrubrics.py --results-dir results/new_run
```

### Weighted rubrics analysis shows zero files

Make sure the `--results-dir` points to the directory containing XML outputs:

```powershell
Get-ChildItem results/rubrics_dual
```

Then run:

```powershell
python rubrics_analysis.py --results-dir results/rubrics_dual --mode weighted7
```
