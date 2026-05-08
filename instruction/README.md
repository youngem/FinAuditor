# FinCritic - AI-Powered Investment Report Verification System

A ReAct-based verification system for validating AI-generated investment analysis reports using multi-modal data alignment.

## Project Overview

FinCritic verifies investment reports by:
1. Extracting atomic claims from reports
2. Cross-referencing with earnings call transcripts
3. Validating numerical claims with stock data
4. Generating ReAct-style XML training data

## Architecture

```
fincritic_clean/
├── config.py                    # Configuration
├── data_loader.py               # Multi-modal data alignment
├── stock_analyzer.py            # Stock data + code execution sandbox
├── semantic_search.py           # Semantic search engine
├── verification_agent.py        # ReAct verification agent
├── main.py                      # Main program
├── requirements.txt             # Dependencies
├── publicData.csv               # Research reports (560KB+)
├── ECTsum/                      # Earnings call transcripts
├── stock_data_akshare/          # Historical stock data
└── results/                     # Generated XML files
    ├── {doc_id}_code_interpreter.xml
    └── {doc_id}_pure_llm.xml
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up API keys
export SILICONFLOW_API_KEY="your_api_key"
export SERPER_API_KEY="your_serper_key"
```

## Configuration

Edit `config.py` to set:
- API keys (Silicon Flow, Serper)
- Model name
- System parameters (temperature, max steps, etc.)

## Usage

### Test Mode (2 reports)
```bash
python main.py --test
```

### Limited Processing
```bash
python main.py --max-items 10
```

### Full Processing
```bash
python main.py
```

## Data Flow

1. **Data Loading** (`data_loader.py`)
   - Reads publicData.csv
   - Matches transcripts and stock data
   - Cleans HTML from reports

2. **Claim Extraction** (`verification_agent.py`)
   - Extracts 5-10 atomic claims per report
   - Rewrites claims to be self-contained

3. **Verification** (ReAct Loop)
   - **Semantic Search**: Find evidence in transcript
   - **Python Interpreter**: Calculate financial metrics
   - **Verdict**: SUPPORTED / REFUTED / INCONCLUSIVE

4. **Output** (XML Format)
   - `{doc_id}_code_interpreter.xml` - WITH tools
   - `{doc_id}_pure_llm.xml` - WITHOUT tools (ablation)

## Ablation Experiment

The system runs two verification modes:
- **Experiment Group**: Agent can use tools (semantic_search + python_interpreter)
- **Control Group**: Agent without tools (pure LLM reasoning)

This tests the hypothesis that tool usage improves verification accuracy.

## XML Output Format

```xml
<VerificationReport>
  <ReportID>7_36</ReportID>
  <Ticker>MDT</Ticker>
  <Claims>
    <Claim>
      <Statement>Revenue grew 2%</Statement>
      <Think>Need to verify growth rate...</Think>
      <Tool name="semantic_search">Q2 revenue growth</Tool>
      <Observation>Found: "Revenue $7.847B, up 2%"</Observation>
      <Tool name="python_interpreter">
        <Code>growth = (7.847 - 7.647) / 7.647 * 100</Code>
      </Tool>
      <Observation>Calculated: 2.62%</Observation>
      <Verdict>SUPPORTED</Verdict>
      <Reason>Both transcript and calculation confirm 2% growth</Reason>
      <Evidence>CFO statement in earnings call</Evidence>
    </Claim>
  </Claims>
</VerificationReport>
```

## Tools

### 1. Semantic Search
- Uses sentence-transformers (all-MiniLM-L6-v2)
- Chunks transcript by speaker
- Returns top-k most similar passages

### 2. Python Interpreter
- Sandboxed code execution
- Blacklist: import, eval, exec, open, os, sys
- Available: df (stock data), pd (pandas), np (numpy)

### 3. Stock Data Provider
- Time consistency enforcement
- Future return calculation (for ground truth)
- Statistical analysis (mean, std, volatility)

## Key Features

1. **Time Consistency**: System only accesses data before report date
2. **Ground Truth**: Combines CSV labels with actual stock price movements
3. **Safety**: Code execution sandbox prevents malicious operations
4. **Semantic Understanding**: Deep learning replaces regex matching

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn
- sentence-transformers
- openai (for Silicon Flow API)
- beautifulsoup4 (HTML cleaning)

## Notes

- First run downloads sentence-transformer model (~90MB)
- Large CSV files are processed in chunks
- Results are saved incrementally to prevent data loss

## Next Steps

1. Run test mode to verify system works
2. Process full dataset
3. Analyze XML outputs for training data quality
4. Train reward model using ReAct traces

## Troubleshooting

**API errors:**
Ensure API keys are set correctly in environment variables or config.py

**Missing data:**
Check that publicData.csv, ECTsum/, and stock_data_akshare/ exist
