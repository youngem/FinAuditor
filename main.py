import os
import json
import time
import logging
import argparse
from datetime import datetime
from typing import Dict, List, Optional
from openai import OpenAI

from config import (
    APIConfig,
    SystemConfig,
    PathConfig,
    EXPERIMENTS,
    DATASET_CONFIGS,
)
from data_loader import ResearchDataLoader
from stock_analyzer import StockDataProvider, CodeInterpreter
from semantic_search import SemanticSearchEngine
from verification_agent import VerificationAgent
from rubrics_evaluator import RubricsEvaluator
from serper_search import SerperSearchTool
from direct_scorer import DirectScorer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class FinCriticSystem:
    """
    Main verification & evaluation system orchestrating all components
    """

    def __init__(
        self,
        experiments: List[str] = None,
        max_items: int = None,
        start_idx: int = 0,
        resume: bool = True,
        worker_id: int = 0,
        num_workers: int = 3,
        dataset: str = "earnings2insights",
        skip_rubrics: bool = False,
    ):
        self.max_items = max_items
        self.start_idx = start_idx
        self.resume = resume
        self.skip_rubrics = skip_rubrics
        self.worker_id = worker_id
        self.num_workers = num_workers

        if num_workers < 1:
            raise ValueError("--num-workers must be >= 1")
        if worker_id < 0 or worker_id >= num_workers:
            raise ValueError(
                f"--worker-id must be in [0, {num_workers - 1}], got {worker_id}"
            )
        if not APIConfig.SILICONFLOW_KEYS_POOL:
            raise ValueError(
                "No SiliconFlow API key configured. Set SILICONFLOW_API_KEY or "
                "SILICONFLOW_API_KEYS in your environment. See .env.example."
            )

        # Select API key by worker_id.
        key_index = worker_id % len(APIConfig.SILICONFLOW_KEYS_POOL)
        self.current_api_key = APIConfig.SILICONFLOW_KEYS_POOL[key_index]

        logger.info("=" * 60)
        logger.info(f"Worker ID: {worker_id}/{num_workers}")
        logger.info(f"Using Key Index: {key_index} (starts with {self.current_api_key[:8]}...)")
        logger.info(f"Dataset: {dataset}")
        logger.info("=" * 60)

        # 加载数据集配置
        if dataset not in DATASET_CONFIGS:
            raise ValueError(
                f"Unknown dataset: {dataset}. "
                f"Available: {list(DATASET_CONFIGS.keys())}"
            )
        self.dataset_config = DATASET_CONFIGS[dataset]

        # 选择实验
        if experiments:
            self.experiments = [EXPERIMENTS[e] for e in experiments if e in EXPERIMENTS]
        else:
            self.experiments = list(EXPERIMENTS.values())

        logger.info(f"Selected experiments: {[e['id'] for e in self.experiments]}")

        PathConfig.ensure_directories()
        self._run_preflight_checks()

        # 初始化 OpenAI client
        self.client = OpenAI(
            api_key=self.current_api_key,
            base_url=APIConfig.SILICONFLOW_BASE_URL,
        )

        # 初始化 verification agent
        self.agent = VerificationAgent(
            client=self.client,
            model=APIConfig.MODEL_NAME,
            temperature=SystemConfig.TEMPERATURE,
            reasoning_cooldown=SystemConfig.REASONING_COOLDOWN,
        )

        # 初始化 rubrics evaluator
        self.rubrics_evaluator = RubricsEvaluator(
            client=self.client,
            model=APIConfig.MODEL_NAME,
            temperature=0.1,
            cooldown=SystemConfig.REASONING_COOLDOWN,
        )
        self.direct_scorer = DirectScorer(
            client=self.client,
            model=APIConfig.MODEL_NAME,
            temperature=0.1,
            cooldown=SystemConfig.REASONING_COOLDOWN,
        )

        # 初始化 data loader (使用数据集配置)
        ds = self.dataset_config
        self.loader = ResearchDataLoader(
            csv_path=ds["csv_path"],
            ectsum_path=ds["ectsum_path"],
            stock_path=ds["stock_path"],
            column_mapping=ds.get("column_mapping"),
        )

        # 初始化 Serper (可选)
        api_keys = [key.strip() for key in APIConfig.SERPER_API_KEYS if key.strip()]
        self.serper_tool = (
            SerperSearchTool(api_keys=api_keys, base_url=APIConfig.SERPER_URL)
            if api_keys
            else None
        )

        # 加载 checkpoint
        self.checkpoint_path = SystemConfig.CHECKPOINT_FILE
        self.processed_docs = self._load_checkpoint() if resume else set()

        logger.info("FinCritic system initialized")

    def _run_preflight_checks(self):
        ds = self.dataset_config
        required_paths = [ds["csv_path"], ds["ectsum_path"], ds["stock_path"]]

        for path in required_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Required path missing: {path}")

        if not self.current_api_key or "sk-" not in self.current_api_key:
            logger.warning("API key looks invalid")

        logger.info("Preflight checks passed")

    def _load_checkpoint(self) -> set:
        if not os.path.exists(self.checkpoint_path):
            return set()
        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            processed = set(data.get("processed", []))
            logger.info(f"Resuming from checkpoint with {len(processed)} completed reports")
            return processed
        except Exception as e:
            logger.warning(f"Failed to read checkpoint ({e}), starting fresh")
            return set()

    def _update_checkpoint(self, doc_id: str):
        try:
            self.processed_docs.add(doc_id)
            payload = {
                "processed": sorted(self.processed_docs),
                "updated_at": datetime.now().isoformat(),
            }
            os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
            with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Checkpoint save failed: {e}")

    def save_xml(self, file_path: str, content: str):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write("<VerificationReport>\n")
            f.write(content)
            f.write("\n</VerificationReport>")

    def _process_direct_scoring(self, item: dict, experiment: dict) -> str:
        """
        baseline_direct_scoring 的专用处理路径
        LLM 直接打 1-7 分, 不经过 verification 也不用 checklist
        """
        doc_id = item["doc_id"]
        ticker = item["ticker"]
        report_text = item["report_text"]

        logger.info(f"  Running direct scoring for {doc_id}...")

        try:
            eval_result = self.direct_scorer.evaluate(report_text)
            scoring_xml = self.direct_scorer.format_evaluation_xml(eval_result)
        except Exception as e:
            logger.error(f"Direct scoring failed: {e}")
            scoring_xml = f"<DirectScoringEvaluation><e>{str(e)}</e></DirectScoringEvaluation>"

        earnings_date = item.get("earnings_date", "unknown")
        full_xml = f"""<ReportID>{doc_id}</ReportID>
<Ticker>{ticker}</Ticker>
<Company>{item['company']}</Company>
<Timestamp>{datetime.now().isoformat()}</Timestamp>
<EarningsDate>{earnings_date}</EarningsDate>
<Experiment>
  <ID>{experiment['id']}</ID>
  <Label>{experiment['label']}</Label>
  <Description>LLM directly scores 1-7 without checklist</Description>
</Experiment>

{scoring_xml}

<QualityScores>
  <Clarity>{item['quality_scores']['clarity']}</Clarity>
  <Logic>{item['quality_scores']['logic']}</Logic>
  <Persuasiveness>{item['quality_scores']['persuasiveness']}</Persuasiveness>
  <Readability>{item['quality_scores']['readability']}</Readability>
  <Usefulness>{item['quality_scores']['usefulness']}</Usefulness>
</QualityScores>
"""
        return full_xml

    def process_single_report(self, item: dict, experiment: dict) -> str:
        """
        Process a single report with given experiment configuration
        V4: baseline_direct_scoring 走独立路径;
            其余实验传递 experiment_config 给 verification_agent
        """
        doc_id = item["doc_id"]
        ticker = item["ticker"]
        report_text = item["report_text"]

        logger.info(
            f"Processing: {doc_id} ({ticker}) | Experiment: {experiment['label']}"
        )

        # baseline_direct_scoring: 只做 LLM 直接打分, 不做 verification
        if experiment["id"] == "baseline_direct_scoring":
            return self._process_direct_scoring(item, experiment)

        # 初始化 semantic search engine
        try:
            semantic_engine = SemanticSearchEngine(item["transcript_path"])
        except Exception as e:
            logger.error(f"Failed to load semantic engine: {e}")
            return f"<e>Failed to load transcript: {e}</e>"

        # 初始化 stock data
        try:
            stock_provider = StockDataProvider(item["stock_csv_path"])
            code_interpreter = CodeInterpreter()
            # 截断股价数据到财报日期之前
            earnings_date = item.get("earnings_date")
            if earnings_date:
                import pandas as pd
                cutoff = pd.to_datetime(earnings_date)
                stock_provider.df = stock_provider.df[stock_provider.df['date'] < cutoff].copy()
            stock_df = stock_provider.df
        except Exception as e:
            logger.error(f"Failed to load stock data: {e}")
            return f"<e>Failed to load stock data: {e}</e>"

        # 构建工具字典 (只放实际可用的工具)
        tools = {
            "semantic_search": (
                semantic_engine
                if experiment.get("use_semantic_search", True)
                else None
            ),
            "code_interpreter": (
                code_interpreter
                if experiment.get("use_code_interpreter", True)
                else None
            ),
            "stock_df": (
                stock_df if experiment.get("use_code_interpreter", True) else None
            ),
            "stock_provider": stock_provider,
            "web_search": (
                self.serper_tool
                if experiment.get("use_web_search", True)
                else None
            ),
            "earnings_date": item.get("earnings_date"),
            "has_tables": item.get("has_table", False),
        }

        # ===== 第一部分: 验证推荐 (Verification) =====
        try:
            xml_output = self.agent.verify_report(
                report_text=report_text,
                tools=tools,
                ground_truth=item["ground_truth"],
                use_tools=experiment.get("use_tools", True),
                experiment_config=experiment,
            )
        except Exception as e:
            logger.error(f"Verification failed: {e}")
            xml_output = f"<e>{str(e)}</e>"

        # ===== 第二部分: Rubrics 质量评估 =====
        rubrics_xml = ""
        if not self.skip_rubrics:
            try:
                logger.info(f"  Running rubrics evaluation for {doc_id}...")
                eval_result = self.rubrics_evaluator.evaluate_all_dimensions(
                    report_text
                )
                rubrics_xml = self.rubrics_evaluator.format_evaluation_xml(eval_result)
            except Exception as e:
                logger.error(f"Rubrics evaluation failed: {e}")
                rubrics_xml = f"<RubricsEvaluation><e>{str(e)}</e></RubricsEvaluation>"

        # ===== 构建完整 XML =====
        earnings_date = item.get("earnings_date", "unknown")
        full_xml = f"""<ReportID>{doc_id}</ReportID>
<Ticker>{ticker}</Ticker>
<Company>{item['company']}</Company>
<Timestamp>{datetime.now().isoformat()}</Timestamp>
<EarningsDate>{earnings_date}</EarningsDate>
<HasTable>{item.get('has_table', False)}</HasTable>
<TablesIncluded>{item.get('tables_included', True)}</TablesIncluded>
<Experiment>
  <ID>{experiment['id']}</ID>
  <Label>{experiment['label']}</Label>
  <UseTools>{experiment.get('use_tools', True)}</UseTools>
  <ReasoningMode>{experiment.get('reasoning_mode', 'react')}</ReasoningMode>
  <IncludeTables>{experiment.get('include_tables', True)}</IncludeTables>
</Experiment>

{xml_output}

{rubrics_xml}

<QualityScores>
  <Clarity>{item['quality_scores']['clarity']}</Clarity>
  <Logic>{item['quality_scores']['logic']}</Logic>
  <Persuasiveness>{item['quality_scores']['persuasiveness']}</Persuasiveness>
  <Readability>{item['quality_scores']['readability']}</Readability>
  <Usefulness>{item['quality_scores']['usefulness']}</Usefulness>
</QualityScores>
"""
        return full_xml

    def run_experiments(self) -> Dict:
        logger.info("\n" + "=" * 80)
        logger.info("STARTING FINCRITIC EXPERIMENTS")
        logger.info("=" * 80)

        results = {
            "total_reports": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "experiments": {exp["id"]: [] for exp in self.experiments},
        }

        # 对每个实验加载对应配置的数据
        for experiment in self.experiments:
            include_tables = experiment.get("include_tables", True)
            table_removal_mode = experiment.get("table_removal_mode", "relational_text")

            data_queue = self.loader.get_data_queue(
                max_items=self.max_items,
                start_idx=self.start_idx,
                include_tables=include_tables,
                table_removal_mode=table_removal_mode,
            )

            if not data_queue:
                logger.error(f"No data loaded for experiment {experiment['id']}!")
                continue

            results["total_reports"] = max(results["total_reports"], len(data_queue))

            mode_str = "ON" if include_tables else f"OFF({table_removal_mode})"
            logger.info(
                f"\nExperiment: {experiment['label']} | "
                f"{len(data_queue)} reports | tables={mode_str}"
            )

            for idx, item in enumerate(data_queue):
                doc_id = item["doc_id"]
                global_idx = self.start_idx + idx

                if global_idx % self.num_workers != self.worker_id:
                    continue

                output_path = os.path.join(
                    SystemConfig.RESULTS_PATH, experiment["id"], f"{doc_id}.xml"
                )

                # 断点续传
                if self.resume and os.path.exists(output_path):
                    logger.info(f"  Skipping {doc_id} (exists)")
                    results["experiments"][experiment["id"]].append(output_path)
                    results["skipped"] += 1
                    continue

                try:
                    xml_output = self.process_single_report(item, experiment)
                    self.save_xml(output_path, xml_output)
                    results["experiments"][experiment["id"]].append(output_path)
                    results["processed"] += 1
                    self._update_checkpoint(f"{experiment['id']}_{doc_id}")
                    logger.info(
                        f"  [{global_idx}] {doc_id} completed"
                    )
                except Exception as e:
                    logger.error(f"  [{global_idx}] {doc_id} failed: {e}")
                    results["failed"] += 1

                time.sleep(SystemConfig.VERIFICATION_COOLDOWN)

        # 汇总
        logger.info("\n" + "=" * 80)
        logger.info("EXPERIMENTS COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Processed: {results['processed']}")
        logger.info(f"Skipped: {results['skipped']}")
        logger.info(f"Failed: {results['failed']}")

        for exp in self.experiments:
            count = len(results["experiments"][exp["id"]])
            logger.info(f"  {exp['label']}: {count} results")

        return results


def main():
    parser = argparse.ArgumentParser(
        description="FinCritic Verification & Evaluation System V4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --test                           # Test with 2 reports
  python main.py --max-items 10                   # Process 10 reports
  python main.py --experiment fincritic_full       # Run only full system
  python main.py --experiment ablation_no_tables   # Run table ablation
  python main.py --dataset earnings2insights       # Use specific dataset
  python main.py --skip-rubrics                    # Skip quality eval (faster)
  python main.py --eval                            # Run evaluation after processing
  python main.py --worker-id 0                     # Use API Key #0
        """,
    )

    parser.add_argument("--test", action="store_true", help="Test mode (2 reports)")
    parser.add_argument("--max-items", type=int, default=None, help="Max items to process")
    parser.add_argument("--start", type=int, default=0, help="Starting index")
    parser.add_argument(
        "--experiment",
        type=str,
        action="append",
        choices=list(EXPERIMENTS.keys()),
        help="Specific experiment(s) to run",
    )
    parser.add_argument("--no-resume", action="store_true", help="Start fresh")
    parser.add_argument("--list-experiments", action="store_true", help="List experiments")
    parser.add_argument("--eval", action="store_true", help="Run evaluation after processing")
    parser.add_argument("--worker-id", type=int, default=0, help="Worker ID, zero-based")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=3,
        help="Total number of parallel workers used for modulo sharding",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="earnings2insights",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to use",
    )
    parser.add_argument(
        "--skip-rubrics",
        action="store_true",
        help="Skip rubrics quality evaluation (faster)",
    )

    args = parser.parse_args()

    if args.list_experiments:
        print("\nAvailable Experiments:")
        print("-" * 60)
        for exp_id, exp in EXPERIMENTS.items():
            print(f"\n{exp_id}:")
            print(f"  Label: {exp['label']}")
            print(f"  Description: {exp.get('description', 'N/A')}")
            print(f"  Tools: {exp.get('use_tools', True)}")
            print(f"  Tables: {exp.get('include_tables', True)}")
        print("\nAvailable Datasets:")
        for ds_id, ds in DATASET_CONFIGS.items():
            print(f"  {ds_id}: {ds['name']}")
        return

    max_items = 2 if args.test else args.max_items
    if args.test:
        logger.info("Running in TEST mode (2 reports)")

    try:
        system = FinCriticSystem(
            experiments=args.experiment,
            max_items=max_items,
            start_idx=args.start,
            resume=not args.no_resume,
            worker_id=args.worker_id,
            num_workers=args.num_workers,
            dataset=args.dataset,
            skip_rubrics=args.skip_rubrics,
        )

        results = system.run_experiments()

        if args.eval:
            logger.info("\nStarting evaluation...")
            try:
                from evaluate_metrics import main as eval_main

                eval_main()
                logger.info("Evaluation complete.")
            except ImportError:
                logger.warning("evaluate_metrics.py not found")
            except Exception as e:
                logger.error(f"Evaluation failed: {e}")
        else:
            logger.info(
                "\nProcessing complete. Run with --eval to evaluate, "
                "or run 'python evaluate_metrics.py' separately."
            )

    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise


if __name__ == "__main__":
    main()
