"""
Data Loader - V3
Multi-modal data alignment: report - transcript - stock data
Supports: multi-dataset, table detection/removal, stock-price ground truth

V3 changes vs V2:
  1. New: _estimate_earnings_date() - 从 company_name 推算 earnings call 日期
  2. Fix: 表格检测顺序 - 先在原始 HTML 上检测，再清理
  3. New: stock CSV 时间覆盖校验 - 跳过日期不在范围内的数据项
  4. New: item 字典新增 earnings_date 字段
"""
import os
import re
import logging
import pandas as pd
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from difflib import SequenceMatcher

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# 表格检测与移除工具函数
# =============================================================================

def detect_tables_in_text(text: str) -> bool:
    """
    检测报告文本中是否包含表格
    检查 HTML table 标签, Markdown 表格, 以及制表符对齐的数字表格
    """
    if not text:
        return False

    # HTML 表格
    if re.search(r"<table[\s>]", text, re.IGNORECASE):
        return True

    # Markdown 表格 (至少一行 | xxx | xxx |)
    if re.search(r"\|.+\|.+\|", text):
        # 需要至少两行才确认是表格
        pipe_lines = [line for line in text.split("\n") if re.match(r"\s*\|.+\|", line)]
        if len(pipe_lines) >= 2:
            return True

    # 制表符对齐的数字列 (连续3行以上有2个以上tab分隔的数字)
    tab_number_lines = 0
    for line in text.split("\n"):
        cells = re.split(r"\t+", line.strip())
        number_cells = sum(1 for c in cells if re.match(r"^[\$\-\+]?[\d,]+\.?\d*%?$", c.strip()))
        if len(cells) >= 3 and number_cells >= 2:
            tab_number_lines += 1
        else:
            tab_number_lines = 0
        if tab_number_lines >= 3:
            return True

    return False


def delete_tables_from_text(text: str) -> str:
    """
    从报告文本中完全删除表格, 替换为占位符
    这是最粗暴的方式, 用作ablation实验的对照组 (baseline)
    对比: remove_tables_from_text() 会保留数据关系
    """
    if not text:
        return text

    result = text

    # 删除 HTML 表格
    result = re.sub(r"<table[\s\S]*?</table>", " [TABLE REMOVED] ", result, flags=re.IGNORECASE)

    # 删除 Markdown 表格
    lines = result.split("\n")
    cleaned_lines = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if re.match(r"\s*\|.+\|", stripped) or re.match(r"\s*\|[\-\s\|:]+\|", stripped):
            if not in_table:
                cleaned_lines.append(" [TABLE REMOVED] ")
                in_table = True
            continue
        in_table = False
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)

    # 删除制表符对齐的数字块
    lines = result.split("\n")
    cleaned_lines = []
    tab_block = []
    for line in lines:
        cells = re.split(r"\t+", line.strip())
        number_cells = sum(1 for c in cells if re.match(r"^[\$\-\+]?[\d,]+\.?\d*%?$", c.strip()))
        if len(cells) >= 3 and number_cells >= 2:
            tab_block.append(line)
        else:
            if len(tab_block) >= 3:
                cleaned_lines.append(" [TABLE REMOVED] ")
            else:
                cleaned_lines.extend(tab_block)
            tab_block = []
            cleaned_lines.append(line)

    if len(tab_block) >= 3:
        cleaned_lines.append(" [TABLE REMOVED] ")
    else:
        cleaned_lines.extend(tab_block)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def convert_table_to_relational_text(table_html: str) -> str:
    """
    将单个HTML表格转为保留行列关系的结构化文本

    设计思路:
    - 保留同一行内各列的对应关系 (横向: 同一指标跨时间)
    - 保留同一列内各行的对应关系 (纵向: 同一时间跨指标)
    - 显式标注行列坐标, 让LLM能重建二维关系

    例如:
    | Metric  | Q2    | Q3    | YoY   |
    | Revenue | $1.8B | $2.1B | +15%  |
    | Net Inc | $0.3B | $0.2B | -33%  |

    转为:
    [Structured Data - 2 rows x 4 columns]
    Row "Revenue": Q2=$1.8B, Q3=$2.1B, YoY=+15%
    Row "Net Inc": Q2=$0.3B, Q3=$0.2B, YoY=-33%
    Cross-row comparison under same columns:
      Column "Q2": Revenue=$1.8B vs Net Inc=$0.3B
      Column "Q3": Revenue=$2.1B vs Net Inc=$0.2B
      Column "YoY": Revenue=+15% vs Net Inc=-33%
    [End Structured Data]
    """
    try:
        soup = BeautifulSoup(table_html, "html.parser")
        table = soup.find("table")
        if not table:
            return ""

        rows = table.find_all("tr")
        if not rows:
            return ""

        # 提取表头
        headers = []
        first_row = rows[0]
        for cell in first_row.find_all(["th", "td"]):
            headers.append(cell.get_text(strip=True))

        # 提取数据行, 每行存为 {row_label: str, cells: list}
        data_rows = []
        for row in rows[1:]:
            cells = [cell.get_text(strip=True) for cell in row.find_all(["td", "th"])]
            if cells and any(c.strip() for c in cells):
                data_rows.append(cells)

        if not data_rows:
            # 如果没有数据行, 可能表头本身就是数据
            if headers:
                return f"[Data: {', '.join(h for h in headers if h)}]"
            return ""

        n_rows = len(data_rows)
        n_cols = max(len(headers), max(len(r) for r in data_rows)) if data_rows else len(headers)

        parts = []
        parts.append(f"[Structured Data - {n_rows} data rows x {n_cols} columns]")

        # 第一部分: 逐行输出, 保留横向关系 (同一行内跨列对比)
        for row_cells in data_rows:
            # 第一列通常是行标签(指标名)
            row_label = row_cells[0] if row_cells else "?"
            if headers and len(headers) > 1 and len(row_cells) > 1:
                # 将每个数据与对应的列头配对
                pairs = []
                for col_idx in range(1, min(len(headers), len(row_cells))):
                    col_name = headers[col_idx]
                    val = row_cells[col_idx]
                    if col_name.strip() and val.strip():
                        pairs.append(f"{col_name}={val}")
                if pairs:
                    parts.append(f'Row "{row_label}": {", ".join(pairs)}')
                else:
                    parts.append(f'Row: {", ".join(c for c in row_cells if c.strip())}')
            else:
                parts.append(f'Row: {", ".join(c for c in row_cells if c.strip())}')

        # 第二部分: 纵向关系 (同一列内跨行对比)
        # 只在行数>=2且列数>=2时生成, 避免冗余
        if n_rows >= 2 and len(headers) > 1:
            parts.append("Cross-row comparison under same columns:")
            row_labels = [r[0] if r else "?" for r in data_rows]
            for col_idx in range(1, len(headers)):
                col_name = headers[col_idx] if col_idx < len(headers) else f"Col{col_idx}"
                if not col_name.strip():
                    continue
                col_values = []
                for row_idx, row_cells in enumerate(data_rows):
                    if col_idx < len(row_cells) and row_cells[col_idx].strip():
                        label = row_labels[row_idx]
                        val = row_cells[col_idx]
                        col_values.append(f"{label}={val}")
                if len(col_values) >= 2:
                    parts.append(f'  Column "{col_name}": {" vs ".join(col_values)}')

        parts.append("[End Structured Data]")
        return "\n".join(parts)

    except Exception as e:
        logger.warning(f"Failed to convert table: {e}")
        return "[Structured Data: conversion failed]"


def convert_markdown_table_to_relational_text(lines: List[str]) -> str:
    """
    将Markdown表格行转为保留行列关系的结构化文本, 逻辑同HTML版本
    """
    if not lines:
        return ""

    headers = []
    data_rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # 跳过分隔行
        if all(re.match(r"^[\-:\s]+$", c) for c in cells if c.strip()):
            continue
        if not headers:
            headers = cells
        else:
            data_rows.append(cells)

    if not data_rows:
        if headers:
            return f"[Data: {', '.join(h for h in headers if h)}]"
        return ""

    n_rows = len(data_rows)
    n_cols = max(len(headers), max(len(r) for r in data_rows)) if data_rows else len(headers)

    parts = []
    parts.append(f"[Structured Data - {n_rows} data rows x {n_cols} columns]")

    # 横向关系
    for row_cells in data_rows:
        row_label = row_cells[0] if row_cells else "?"
        if headers and len(headers) > 1 and len(row_cells) > 1:
            pairs = []
            for col_idx in range(1, min(len(headers), len(row_cells))):
                col_name = headers[col_idx]
                val = row_cells[col_idx]
                if col_name.strip() and val.strip():
                    pairs.append(f"{col_name}={val}")
            if pairs:
                parts.append(f'Row "{row_label}": {", ".join(pairs)}')
            else:
                parts.append(f'Row: {", ".join(c for c in row_cells if c.strip())}')
        else:
            parts.append(f'Row: {", ".join(c for c in row_cells if c.strip())}')

    # 纵向关系
    if n_rows >= 2 and len(headers) > 1:
        parts.append("Cross-row comparison under same columns:")
        row_labels = [r[0] if r else "?" for r in data_rows]
        for col_idx in range(1, len(headers)):
            col_name = headers[col_idx] if col_idx < len(headers) else f"Col{col_idx}"
            if not col_name.strip():
                continue
            col_values = []
            for row_idx, row_cells in enumerate(data_rows):
                if col_idx < len(row_cells) and row_cells[col_idx].strip():
                    col_values.append(f"{row_labels[row_idx]}={row_cells[col_idx]}")
            if len(col_values) >= 2:
                parts.append(f'  Column "{col_name}": {" vs ".join(col_values)}')

    parts.append("[End Structured Data]")
    return "\n".join(parts)


def remove_tables_from_text(text: str) -> str:
    """
    从报告文本中移除表格的二维格式, 转为保留行列关系的结构化文本

    核心设计:
    - 不是删除数据, 也不是简单平铺数据
    - 显式保留横向关系 (同一行内各列对比)
    - 显式保留纵向关系 (同一列内各行对比)
    - 这样ablation实验测的是: "表格二维可视化格式"的增量价值
      而不是"数据本身"或"数据关系"的价值
    """
    if not text:
        return text

    result = text

    # HTML表格: 提取行列关系后替换
    def replace_html_table(match):
        table_html = match.group(0)
        converted = convert_table_to_relational_text(table_html)
        return f"\n{converted}\n" if converted else " "

    result = re.sub(
        r"<table[\s\S]*?</table>",
        replace_html_table,
        result,
        flags=re.IGNORECASE
    )

    # Markdown表格: 收集表格行, 转为关系文本
    lines = result.split("\n")
    cleaned_lines = []
    md_table_lines = []
    for line in lines:
        stripped = line.strip()
        is_table_line = bool(re.match(r"\s*\|.+\|", stripped))
        is_separator = bool(re.match(r"\s*\|[\-\s\|:]+\|", stripped))

        if is_table_line or is_separator:
            md_table_lines.append(stripped)
            continue

        # 当前行不是表格行, 处理之前收集的表格
        if md_table_lines:
            converted = convert_markdown_table_to_relational_text(md_table_lines)
            if converted:
                cleaned_lines.append(converted)
            md_table_lines = []

        cleaned_lines.append(line)

    # 处理末尾残留的表格行
    if md_table_lines:
        converted = convert_markdown_table_to_relational_text(md_table_lines)
        if converted:
            cleaned_lines.append(converted)

    result = "\n".join(cleaned_lines)

    # 制表符对齐的数字块: 转为结构化文本
    lines = result.split("\n")
    cleaned_lines = []
    tab_block = []
    for line in lines:
        cells = re.split(r"\t+", line.strip())
        number_cells = sum(1 for c in cells if re.match(r"^[\$\-\+]?[\d,]+\.?\d*%?$", c.strip()))
        if len(cells) >= 3 and number_cells >= 2:
            tab_block.append(line.strip())
        else:
            if len(tab_block) >= 3:
                parts = [f"[Structured Data - {len(tab_block)} rows]"]
                for block_line in tab_block:
                    cells = re.split(r"\t+", block_line.strip())
                    parts.append("Row: " + ", ".join(c for c in cells if c.strip()))
                parts.append("[End Structured Data]")
                cleaned_lines.append("\n".join(parts))
            else:
                cleaned_lines.extend(tab_block)
            tab_block = []
            cleaned_lines.append(line)

    if len(tab_block) >= 3:
        parts = [f"[Structured Data - {len(tab_block)} rows]"]
        for block_line in tab_block:
            cells = re.split(r"\t+", block_line.strip())
            parts.append("Row: " + ", ".join(c for c in cells if c.strip()))
        parts.append("[End Structured Data]")
        cleaned_lines.append("\n".join(parts))
    else:
        cleaned_lines.extend(tab_block)

    result = "\n".join(cleaned_lines)

    # 清理多余空白
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


# =============================================================================
# 数据加载器
# =============================================================================

class ResearchDataLoader:
    """
    Multi-modal data alignment system
    Links research reports with transcripts and stock data
    Supports multiple datasets through column_mapping
    """

    def __init__(
        self,
        csv_path: str,
        ectsum_path: str,
        stock_path: str,
        column_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize data loader

        Args:
            csv_path: Path to the main CSV file
            ectsum_path: Path to transcript folder
            stock_path: Path to stock data folder
            column_mapping: Optional mapping from standard keys to actual CSV column names
        """
        self.csv_path = csv_path
        self.ectsum_path = ectsum_path
        self.stock_path = stock_path

        # 默认列映射 (兼容 Earnings2Insights 数据集)
        self.col_map = column_mapping or {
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
        }

        # 验证路径
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        if not os.path.exists(ectsum_path):
            raise FileNotFoundError(f"Transcript folder not found: {ectsum_path}")
        if not os.path.exists(stock_path):
            raise FileNotFoundError(f"Stock data folder not found: {stock_path}")

        self._build_lookup_tables()
        self._build_stock_date_ranges()
        logger.info("DataLoader initialized successfully")

    def _build_lookup_tables(self):
        """Build lookup tables for fuzzy matching"""
        self.transcript_folders = {}
        if os.path.exists(self.ectsum_path):
            for folder in os.listdir(self.ectsum_path):
                folder_path = os.path.join(self.ectsum_path, folder)
                if os.path.isdir(folder_path):
                    self.transcript_folders[folder.lower()] = folder
                    self.transcript_folders[folder] = folder

        self.stock_files = {}
        if os.path.exists(self.stock_path):
            for f in os.listdir(self.stock_path):
                if f.endswith(".csv"):
                    ticker = f.split("_")[0].upper()
                    self.stock_files[ticker] = f

        logger.info(f"Found {len(self.transcript_folders)} transcript folders")
        logger.info(f"Found {len(self.stock_files)} stock files")

    def _build_stock_date_ranges(self):
        """
        预加载每个 stock CSV 的日期范围，避免在循环里反复读 CSV。
        存为 {ticker: (min_date, max_date)}
        """
        self.stock_date_ranges = {}
        for ticker, filename in self.stock_files.items():
            filepath = os.path.join(self.stock_path, filename)
            try:
                df_tmp = pd.read_csv(filepath, usecols=[0])
                df_tmp.columns = ["date"]
                dates = pd.to_datetime(df_tmp["date"])
                self.stock_date_ranges[ticker] = (dates.min(), dates.max())
            except Exception as e:
                logger.warning(f"Could not read date range for {ticker}: {e}")
                self.stock_date_ranges[ticker] = (None, None)

        logger.info(f"Built date ranges for {len(self.stock_date_ranges)} stock files")

    def _clean_html(self, html_text: str) -> str:
        """Clean HTML tags from report text"""
        if not html_text or pd.isna(html_text):
            return ""
        soup = BeautifulSoup(html_text, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _fuzzy_match(
        self, query: str, candidates: List[str], threshold: float = 0.6
    ) -> Optional[str]:
        """Find best fuzzy match for query in candidates"""
        query_lower = query.lower()
        best_match = None
        best_score = 0.0

        for candidate in candidates:
            if query_lower == candidate.lower():
                return candidate
            score = SequenceMatcher(None, query_lower, candidate.lower()).ratio()
            if score > best_score and score >= threshold:
                best_score = score
                best_match = candidate

        return best_match

    def _match_transcript(self, company_name: str) -> Optional[str]:
        """Match transcript file based on company name with fuzzy matching"""
        if not company_name:
            return None

        lookup_key = company_name.lower()
        if lookup_key in self.transcript_folders:
            folder_name = self.transcript_folders[lookup_key]
        else:
            folder_name = self._fuzzy_match(
                company_name, list(set(self.transcript_folders.values()))
            )

        if not folder_name:
            logger.warning(f"Transcript not found for {company_name}")
            return None

        transcript_folder = os.path.join(self.ectsum_path, folder_name)

        possible_paths = [
            os.path.join(transcript_folder, "source.txt"),
            os.path.join(transcript_folder, "source.md"),
            os.path.join(transcript_folder, "source", "source.txt"),
            os.path.join(transcript_folder, "source", "source.md"),
            os.path.join(transcript_folder, "transcript.txt"),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path

        for f in os.listdir(transcript_folder):
            if f.endswith(".txt"):
                return os.path.join(transcript_folder, f)

        logger.warning(f"Transcript file not found in {transcript_folder}")
        return None

    def _match_stock_csv(self, ticker: str) -> Optional[str]:
        """Match stock data CSV based on ticker"""
        if not ticker:
            return None

        ticker_upper = ticker.upper()

        if ticker_upper in self.stock_files:
            return os.path.join(self.stock_path, self.stock_files[ticker_upper])

        matched_ticker = self._fuzzy_match(
            ticker_upper, list(self.stock_files.keys()), threshold=0.8
        )
        if matched_ticker:
            return os.path.join(self.stock_path, self.stock_files[matched_ticker])

        logger.warning(f"Stock data not found: {ticker}")
        return None

    def _extract_ticker(self, company_name: str) -> str:
        """Extract ticker from company_name, e.g. 'MDT_q2_2022' -> 'MDT'"""
        if not company_name or pd.isna(company_name):
            return ""
        parts = company_name.split("_")
        return parts[0].upper() if parts else ""

    def _estimate_earnings_date(self, company_name: str) -> Optional[str]:
        """
        从 company_name 推算 earnings call 的大致日期。
        格式: TICKER_qN_YYYY -> 返回 YYYY-MM-DD

        美股 earnings call 通常在季度结束后 3-8 周发布:
          Q1 (Jan-Mar) -> ~Apr 25
          Q2 (Apr-Jun) -> ~Jul 25
          Q3 (Jul-Sep) -> ~Oct 25
          Q4 (Oct-Dec) -> ~Jan 25 (次年)

        注意: 部分公司 fiscal year 与 calendar year 不同
        (如 Deere fiscal Q4 在 Oct 结束, earnings call 在 Nov),
        但用 calendar year 近似, 误差在 1-2 个月内,
        对 day/week/month 级别的验证足够用。
        """
        if not company_name or pd.isna(company_name):
            return None

        parts = company_name.split("_")
        if len(parts) < 3:
            return None

        quarter_str = parts[1].lower()
        try:
            year = int(parts[2])
        except ValueError:
            return None

        quarter_to_date = {
            "q1": (year, 4, 25),
            "q2": (year, 7, 25),
            "q3": (year, 10, 25),
            "q4": (year + 1, 1, 25),
        }

        if quarter_str not in quarter_to_date:
            return None

        y, m, d = quarter_to_date[quarter_str]
        return f"{y:04d}-{m:02d}-{d:02d}"

    def _col(self, key: str) -> str:
        """获取列名映射, 如果 key 不在映射中则返回 key 本身"""
        return self.col_map.get(key, key)

    def get_data_queue(
        self,
        max_items: Optional[int] = None,
        start_idx: int = 0,
        include_tables: bool = True,
        table_removal_mode: str = "relational_text",
    ) -> List[Dict]:
        """
        Load and align all data

        Args:
            max_items: Maximum number of items to load
            start_idx: Starting index for parallel processing
            include_tables: If False, process tables according to table_removal_mode
            table_removal_mode: How to handle tables when include_tables=False
                - "relational_text": 将表格转为保留行列关系的结构化文本 (推荐)
                - "delete": 直接删除表格, 替换为 [TABLE REMOVED] 占位符

        Returns:
            List of aligned data dictionaries
        """
        logger.info(f"Loading data from {self.csv_path}...")

        df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(df)} rows from CSV")

        if start_idx > 0:
            df = df.iloc[start_idx:]
        if max_items:
            df = df.head(max_items)
            logger.info(f"Limited to {max_items} items")

        data_queue = []
        skipped = 0
        skipped_date_mismatch = 0
        table_count = 0

        for idx, row in df.iterrows():
            try:
                doc_id = str(row.get(self._col("doc_id"), idx))
                company_name = str(row.get(self._col("company_name"), ""))
                ticker = self._extract_ticker(company_name)

                # 获取报告原始文本
                report_html = row.get(self._col("report_text"), "")

                # [FIX] 先在原始文本上检测表格 (HTML标签 + 纯文本格式都能检测到)
                has_table = detect_tables_in_text(str(report_html))

                # 再清理 HTML 得到纯文本
                report_text = self._clean_html(report_html)

                if not report_text or len(report_text) < 100:
                    logger.warning(f"Skipping {doc_id}: report too short")
                    skipped += 1
                    continue

                if has_table:
                    table_count += 1

                # 根据配置决定表格处理方式
                if not include_tables and has_table:
                    if table_removal_mode == "delete":
                        report_text_processed = delete_tables_from_text(report_text)
                    else:
                        # 默认: relational_text, 保留行列关系
                        report_text_processed = remove_tables_from_text(report_text)
                else:
                    report_text_processed = report_text

                # 匹配 transcript 和 stock 数据
                transcript_path = self._match_transcript(company_name)
                stock_csv_path = self._match_stock_csv(ticker)

                if not transcript_path:
                    logger.warning(f"Skipping {doc_id}: missing transcript")
                    skipped += 1
                    continue
                if not stock_csv_path:
                    logger.warning(f"Skipping {doc_id}: missing stock data")
                    skipped += 1
                    continue

                # [NEW] 推算 earnings_date
                earnings_date = self._estimate_earnings_date(company_name)

                # [NEW] 校验: earnings_date 是否在 stock CSV 日期范围内
                if earnings_date and ticker in self.stock_date_ranges:
                    stock_min, stock_max = self.stock_date_ranges[ticker]
                    if stock_min is not None and stock_max is not None:
                        earnings_dt = pd.to_datetime(earnings_date)
                        # 允许 60 天容差: earnings call 日期是推算的, 有误差
                        if earnings_dt < stock_min - pd.Timedelta(days=60):
                            logger.warning(
                                f"Skipping {doc_id}: earnings_date {earnings_date} "
                                f"before stock data start {stock_min.date()}"
                            )
                            skipped_date_mismatch += 1
                            continue
                        if earnings_dt > stock_max + pd.Timedelta(days=30):
                            logger.warning(
                                f"Skipping {doc_id}: earnings_date {earnings_date} "
                                f"after stock data end {stock_max.date()}"
                            )
                            skipped_date_mismatch += 1
                            continue

                # 提取 ground truth (人工 decision -- 仅用于比较参考)
                ground_truth = {
                    "decision_day": self._safe_int(row.get(self._col("decision_day"), 0)),
                    "decision_week": self._safe_int(row.get(self._col("decision_week"), 0)),
                    "decision_month": self._safe_int(row.get(self._col("decision_month"), 0)),
                    "label_day": self._safe_int(row.get(self._col("label_day"), 0)),
                    "label_week": self._safe_int(row.get(self._col("label_week"), 0)),
                    "label_month": self._safe_int(row.get(self._col("label_month"), 0)),
                }

                # 提取人工质量分数
                quality_scores = {
                    "clarity": self._safe_float(row.get(self._col("clarity"), 0)),
                    "logic": self._safe_float(row.get(self._col("logic"), 0)),
                    "persuasiveness": self._safe_float(row.get(self._col("persuasiveness"), 0)),
                    "readability": self._safe_float(row.get(self._col("readability"), 0)),
                    "usefulness": self._safe_float(row.get(self._col("usefulness"), 0)),
                }

                item = {
                    "doc_id": doc_id,
                    "ticker": ticker,
                    "company": company_name,
                    "report_text": report_text_processed,
                    "report_text_original": report_text,
                    "has_table": has_table,
                    "tables_included": include_tables or (not has_table),
                    "transcript_path": transcript_path,
                    "stock_csv_path": stock_csv_path,
                    "ground_truth": ground_truth,
                    "quality_scores": quality_scores,
                    "earnings_date": earnings_date,  # [NEW]
                }

                data_queue.append(item)

            except Exception as e:
                logger.error(f"Error processing row {idx}: {e}")
                skipped += 1
                continue

        logger.info(
            f"Successfully aligned {len(data_queue)} data items "
            f"(skipped {skipped}, date_mismatch {skipped_date_mismatch}, "
            f"reports with tables: {table_count})"
        )
        return data_queue

    def _safe_int(self, value) -> int:
        try:
            if pd.isna(value):
                return 0
            return int(float(value))
        except Exception:
            return 0

    def _safe_float(self, value) -> float:
        try:
            if pd.isna(value):
                return 0.0
            return float(value)
        except Exception:
            return 0.0

    def get_statistics(self) -> Dict:
        """Get statistics about available data"""
        df = pd.read_csv(self.csv_path)
        col_company = self._col("company_name")

        stats = {
            "total_reports": len(df),
            "unique_companies": df[col_company].nunique() if col_company in df.columns else 0,
            "transcript_folders": len(set(self.transcript_folders.values())),
            "stock_files": len(self.stock_files),
        }

        aligned = 0
        date_mismatch = 0
        for _, row in df.iterrows():
            company_name = str(row.get(col_company, ""))
            ticker = self._extract_ticker(company_name)
            if self._match_transcript(company_name) and self._match_stock_csv(ticker):
                # 检查日期覆盖
                earnings_date = self._estimate_earnings_date(company_name)
                if earnings_date and ticker in self.stock_date_ranges:
                    stock_min, stock_max = self.stock_date_ranges[ticker]
                    if stock_min is not None and stock_max is not None:
                        earnings_dt = pd.to_datetime(earnings_date)
                        if (earnings_dt < stock_min - pd.Timedelta(days=60) or
                                earnings_dt > stock_max + pd.Timedelta(days=30)):
                            date_mismatch += 1
                            continue
                aligned += 1

        stats["aligned_items"] = aligned
        stats["date_mismatch_items"] = date_mismatch
        return stats


if __name__ == "__main__":
    loader = ResearchDataLoader(
        csv_path="publicDataO.csv",
        ectsum_path="ECTsum",
        stock_path="stock_data_akshare",
    )

    print("\n=== Data Statistics ===")
    stats = loader.get_statistics()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n=== Sample Data (with tables) ===")
    data = loader.get_data_queue(max_items=3, include_tables=True)
    for item in data:
        print(f"\nDoc ID: {item['doc_id']}")
        print(f"  Ticker: {item['ticker']}")
        print(f"  Has Table: {item['has_table']}")
        print(f"  Earnings Date: {item['earnings_date']}")
        print(f"  Report length: {len(item['report_text'])} chars")

    print("\n=== Sample Data (without tables) ===")
    data_no_table = loader.get_data_queue(max_items=3, include_tables=False)
    for item in data_no_table:
        print(f"\nDoc ID: {item['doc_id']}")
        print(f"  Tables Included: {item['tables_included']}")
        print(f"  Report length: {len(item['report_text'])} chars")

    queue = loader.get_data_queue(max_items=5)
    for item in queue:
        print(f"\nDoc: {item['doc_id']}")
        print(f"  earnings_date:  {item['earnings_date']}")
        print(f"  quality_scores: {item['quality_scores']}")
        print(f"  ground_truth:   {item['ground_truth']}")
        print(f"  stock_csv:      {item['stock_csv_path']}")