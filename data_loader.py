"""
Data Loader - V3
Multi-modal data alignment: report - transcript - stock data
Supports: multi-dataset, table detection/removal, stock-price ground truth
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

=============

def detect_tables_in_text(text: str) -> bool:
    
    if not text:
        return False


    if re.search(r"<table[\s>]", text, re.IGNORECASE):
        return True


    if re.search(r"\|.+\|.+\|", text):
  
        pipe_lines = [line for line in text.split("\n") if re.match(r"\s*\|.+\|", line)]
        if len(pipe_lines) >= 2:
            return True

 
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
   
    if not text:
        return text

    result = text

    result = re.sub(r"<table[\s\S]*?</table>", " [TABLE REMOVED] ", result, flags=re.IGNORECASE)

 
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
  
    try:
        soup = BeautifulSoup(table_html, "html.parser")
        table = soup.find("table")
        if not table:
            return ""

        rows = table.find_all("tr")
        if not rows:
            return ""

    
        headers = []
        first_row = rows[0]
        for cell in first_row.find_all(["th", "td"]):
            headers.append(cell.get_text(strip=True))

 
        data_rows = []
        for row in rows[1:]:
            cells = [cell.get_text(strip=True) for cell in row.find_all(["td", "th"])]
            if cells and any(c.strip() for c in cells):
                data_rows.append(cells)

        if not data_rows:
         
            if headers:
                return f"[Data: {', '.join(h for h in headers if h)}]"
            return ""

        n_rows = len(data_rows)
        n_cols = max(len(headers), max(len(r) for r in data_rows)) if data_rows else len(headers)

        parts = []
        parts.append(f"[Structured Data - {n_rows} data rows x {n_cols} columns]")

   
        for row_cells in data_rows:
      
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
   
    if not lines:
        return ""

    headers = []
    data_rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        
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
  
    if not text:
        return text

    result = text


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

      
        if md_table_lines:
            converted = convert_markdown_table_to_relational_text(md_table_lines)
            if converted:
                cleaned_lines.append(converted)
            md_table_lines = []

        cleaned_lines.append(line)

  
    if md_table_lines:
        converted = convert_markdown_table_to_relational_text(md_table_lines)
        if converted:
            cleaned_lines.append(converted)

    result = "\n".join(cleaned_lines)

 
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


    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()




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
        
        return self.col_map.get(key, key)

    def get_data_queue(
        self,
        max_items: Optional[int] = None,
        start_idx: int = 0,
        include_tables: bool = True,
        table_removal_mode: str = "relational_text",
    ) -> List[Dict]:
        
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

               
                report_html = row.get(self._col("report_text"), "")

             
                has_table = detect_tables_in_text(str(report_html))

                
                report_text = self._clean_html(report_html)

                if not report_text or len(report_text) < 100:
                    logger.warning(f"Skipping {doc_id}: report too short")
                    skipped += 1
                    continue

                if has_table:
                    table_count += 1

                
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

                
                earnings_date = self._estimate_earnings_date(company_name)

            
                if earnings_date and ticker in self.stock_date_ranges:
                    stock_min, stock_max = self.stock_date_ranges[ticker]
                    if stock_min is not None and stock_max is not None:
                        earnings_dt = pd.to_datetime(earnings_date)
                     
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

                
                ground_truth = {
                    "decision_day": self._safe_int(row.get(self._col("decision_day"), 0)),
                    "decision_week": self._safe_int(row.get(self._col("decision_week"), 0)),
                    "decision_month": self._safe_int(row.get(self._col("decision_month"), 0)),
                    "label_day": self._safe_int(row.get(self._col("label_day"), 0)),
                    "label_week": self._safe_int(row.get(self._col("label_week"), 0)),
                    "label_month": self._safe_int(row.get(self._col("label_month"), 0)),
                }

     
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
