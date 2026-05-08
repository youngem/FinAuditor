"""
stock_analyzer.py
股价数据访问、价格变化计算、安全Python沙箱
"""
import io
import ast
import logging
import pandas as pd
import numpy as np
from contextlib import redirect_stdout
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StockDataProvider:
    """
    本地股价数据提供器，强制时间一致性。
    get_dataframe_summary新增earnings_date参数，
    防止agent看到报告发布日之后的未来股价（作弊）。
    """

    def __init__(self, stock_csv_path: str):
        self.stock_csv_path = stock_csv_path
        self.df = pd.read_csv(stock_csv_path)
        self.df.columns = [col.lower() for col in self.df.columns]

        if 'date' not in self.df.columns:
            raise KeyError("Stock CSV must contain a 'date' column")

        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df = self.df.sort_values('date').reset_index(drop=True)

        required_cols = ['date', 'close']
        for col in required_cols:
            if col not in self.df.columns:
                raise KeyError(f"Stock CSV must contain '{col}' column")

        logger.info(f"Loaded {len(self.df)} records from {stock_csv_path}")
        logger.info(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")

    def get_price_on_date(self, target_date: str) -> Optional[float]:
        try:
            target = pd.to_datetime(target_date)
            mask = self.df['date'] >= target
            if mask.any():
                idx = self.df[mask].index[0]
                return float(self.df.loc[idx, 'close'])
            return float(self.df['close'].iloc[-1])
        except Exception as e:
            logger.error(f"Error getting price for {target_date}: {e}")
            return None

    def calculate_price_change(
        self,
        start_date: str,
        horizon: str = "week"
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        horizon_days = {"day": 1, "week": 7, "month": 30}
        days = horizon_days.get(horizon.lower(), 7)

        try:
            start = pd.to_datetime(start_date)
            end = start + timedelta(days=days)

            start_mask = self.df['date'] >= start
            if not start_mask.any():
                return None, None, None
            start_idx = self.df[start_mask].index[0]
            start_price = float(self.df.loc[start_idx, 'close'])

            end_mask = self.df['date'] >= end
            if not end_mask.any():
                end_idx = len(self.df) - 1
            else:
                end_idx = self.df[end_mask].index[0]
            end_price = float(self.df.loc[end_idx, 'close'])

            change_pct = ((end_price - start_price) / start_price) * 100
            return start_price, end_price, change_pct

        except Exception as e:
            logger.error(f"Error calculating price change: {e}")
            return None, None, None

    def get_data_before(self, cutoff_date: str) -> pd.DataFrame:
        cutoff = pd.to_datetime(cutoff_date)
        filtered_df = self.df[self.df['date'] <= cutoff].copy()
        logger.info(f"Filtered to {len(filtered_df)} records before {cutoff_date}")
        return filtered_df

    def get_statistics(self, cutoff_date: str, window_days: int = 30) -> Dict:
        df = self.get_data_before(cutoff_date)
        if len(df) < window_days:
            window_days = len(df)
        recent_df = df.tail(window_days)
        if len(recent_df) == 0:
            return {}
        return {
            'mean_close':   float(recent_df['close'].mean()),
            'std_close':    float(recent_df['close'].std()),
            'min_close':    float(recent_df['close'].min()),
            'max_close':    float(recent_df['close'].max()),
            'last_close':   float(recent_df['close'].iloc[-1]),
            'volatility':   float(recent_df['close'].pct_change().std() * 100) if len(recent_df) > 1 else 0,
            'total_return': float((recent_df['close'].iloc[-1] - recent_df['close'].iloc[0]) / recent_df['close'].iloc[0] * 100) if len(recent_df) > 1 else 0
        }

    def get_dataframe_summary(self, earnings_date: str = None) -> str:
        """
        生成股价数据摘要字符串，注入到agent的prompt里。

        关键修改：新增earnings_date参数。
        传入时只展示该日期及之前的数据，Latest Close显示的是
        earnings_date当天或之前最近交易日的收盘价，
        防止agent看到未来股价（时间一致性）。
        不传入时行为与原版完全一致（向后兼容）。
        """
        if earnings_date is not None:
            cutoff = pd.to_datetime(earnings_date)
            display_df = self.df[self.df['date'] <= cutoff]
            if display_df.empty:
                logger.warning(
                    f"No stock data found on or before {earnings_date}, "
                    "falling back to full dataset."
                )
                display_df = self.df
            date_note = f"（数据截至 earnings call 日期 {earnings_date}，不含未来数据）"
        else:
            display_df = self.df
            date_note = ""

        summary = (
            f"Stock Data Summary{date_note}:\n"
            f"- Total Records: {len(display_df)}\n"
            f"- Date Range: "
            f"{display_df['date'].min().strftime('%Y-%m-%d')} to "
            f"{display_df['date'].max().strftime('%Y-%m-%d')}\n"
            f"- Columns: {', '.join(display_df.columns.tolist())}\n"
            f"- Latest Close: ${display_df['close'].iloc[-1]:.2f}\n"
            f"- Price Range: "
            f"${display_df['close'].min():.2f} - ${display_df['close'].max():.2f}\n"
        )
        return summary


class CodeInterpreter:
    """
    安全Python代码执行沙箱，带防伪造检查。
    agent可以用这个来分析股价数据，做复杂的统计计算。
    """

    BLACKLIST_WORDS = [
        'import', 'eval', 'exec', 'open', '__builtins__', 'subprocess',
        'compile', 'getattr', 'setattr', 'delattr', 'breakpoint', 'input'
    ]

    BLACKLIST_PATTERNS = [
        '__import__', '__builtins__', '__class__', '__base__',
        'os.system', 'os.popen', 'subprocess', 'shell=True'
    ]

    # 检测agent是否在伪造数据
    FABRICATION_PATTERNS = [
        r'df\s*=\s*pd\.DataFrame',
        r'df\s*=\s*\{',
        r'df\s*=\s*\[',
        r'stock_data\s*=',
        r'price\s*=\s*\d+',
    ]

    def __init__(self):
        import re
        self.fabrication_re = [re.compile(p) for p in self.FABRICATION_PATTERNS]
        self.blacklist_word_re = [
            re.compile(r'\b' + word + r'\b', re.IGNORECASE)
            for word in self.BLACKLIST_WORDS
        ]
        logger.info("CodeInterpreter initialized with anti-fabrication checks")

    def _check_blacklist(self, code: str) -> Optional[str]:
        for i, pattern in enumerate(self.blacklist_word_re):
            if pattern.search(code):
                return f'SECURITY: Forbidden keyword detected: {self.BLACKLIST_WORDS[i]}'
        for pattern in self.BLACKLIST_PATTERNS:
            if pattern in code:
                return f'SECURITY: Forbidden pattern detected: {pattern}'
        return None

    def _check_fabrication(self, code: str) -> Optional[str]:
        for pattern in self.fabrication_re:
            if pattern.search(code):
                return f"SECURITY: Code appears to fabricate data. Pattern matched: {pattern.pattern}"
        return None

    def _add_auto_print(self, code: str) -> str:
        lines = code.strip().split('\n')
        if not lines:
            return code
        last_line = lines[-1].strip()
        if last_line.startswith('print') or '=' in last_line or last_line.startswith('#'):
            return code
        lines[-1] = f"print({last_line})"
        return '\n'.join(lines)

    def execute_python_code(self, code_snippet: str, stock_df: pd.DataFrame) -> Dict:
        """
        安全执行agent生成的Python代码。
        提供的环境变量：
        - df：股价DataFrame（只读）
        - pd：pandas
        - np：numpy
        - datetime、timedelta：时间处理
        """
        code_snippet = code_snippet.strip()

        if code_snippet.startswith('```'):
            lines = code_snippet.split('\n')
            lines = [l for l in lines if not l.startswith('```')]
            code_snippet = '\n'.join(lines)

        safe_imports = [
            'import pandas as pd',
            'import math',
            'import numpy as np',
        ]
        check_code = code_snippet
        for si in safe_imports:
            check_code = check_code.replace(si, '')
        blacklist_error = self._check_blacklist(check_code)

        if blacklist_error:
            return {'success': False, 'result': '', 'error': blacklist_error}

        for si in safe_imports:
            code_snippet = code_snippet.replace(si, '')

        fabrication_error = self._check_fabrication(code_snippet)
        if fabrication_error:
            return {'success': False, 'result': '', 'error': fabrication_error}

        if len(code_snippet) > 5000:
            return {'success': False, 'result': '', 'error': 'Code snippet too long (max 5000 chars)'}

        code_snippet = self._add_auto_print(code_snippet)

        local_env = {
            'df': stock_df.copy(),
            'pd': pd,
            'np': np,
            'datetime': datetime,
            'timedelta': timedelta
        }

        safe_builtins = {
            'print': print, 'len': len, 'range': range,
            'enumerate': enumerate, 'zip': zip, 'min': min,
            'max': max, 'sum': sum, 'abs': abs, 'round': round,
            'sorted': sorted, 'map': map, 'filter': filter,
            'any': any, 'all': all, 'pow': pow, 'isinstance': isinstance,
            'list': list, 'dict': dict, 'set': set, 'tuple': tuple,
            'int': int, 'float': float, 'str': str, 'bool': bool,
            'True': True, 'False': False, 'None': None,
            'type': type,
        }

        global_env = {"__builtins__": safe_builtins}

        try:
            f = io.StringIO()
            with redirect_stdout(f):
                exec(code_snippet, global_env, local_env)

            output = f.getvalue()
            if not output and 'result' in local_env:
                output = str(local_env['result'])

            return {
                'success': True,
                'result': output.strip() if output else 'Code executed successfully (no output)',
                'error': ''
            }

        except Exception as e:
            logger.error(f"Code execution error: {e}")
            return {'success': False, 'result': '', 'error': f'{type(e).__name__}: {str(e)}'}


def verify_recommendation_against_price(
    recommendation: str,
    price_change_pct: float,
    hold_threshold: float = 1.0
) -> Tuple[str, str]:
    rec = recommendation.upper().strip()

    if price_change_pct > hold_threshold:
        actual = "UP"
    elif price_change_pct < -hold_threshold:
        actual = "DOWN"
    else:
        actual = "FLAT"

    if rec == "BUY":
        if actual == "UP":
            return "SUPPORTED", f"Buy recommendation correct: price rose {price_change_pct:.2f}%"
        elif actual == "DOWN":
            return "REFUTED", f"Buy recommendation incorrect: price fell {price_change_pct:.2f}%"
        else:
            return "INCONCLUSIVE", f"Buy recommendation: price flat ({price_change_pct:.2f}%)"
    elif rec == "SELL":
        if actual == "DOWN":
            return "SUPPORTED", f"Sell recommendation correct: price fell {price_change_pct:.2f}%"
        elif actual == "UP":
            return "REFUTED", f"Sell recommendation incorrect: price rose {price_change_pct:.2f}%"
        else:
            return "INCONCLUSIVE", f"Sell recommendation: price flat ({price_change_pct:.2f}%)"
    elif rec == "HOLD":
        if actual == "FLAT":
            return "SUPPORTED", f"Hold recommendation correct: price stable ({price_change_pct:.2f}%)"
        else:
            return "INCONCLUSIVE", f"Hold recommendation: price moved {price_change_pct:.2f}%"
    else:
        return "INCONCLUSIVE", f"Unknown recommendation: {rec}"


if __name__ == "__main__":
    provider = StockDataProvider("stock_data_akshare/MDT_2016_2022.csv")

    print("\n=== Stock Data Summary ===")
    print(provider.get_dataframe_summary())

    print("\n=== Stock Data Summary (with earnings_date) ===")
    print(provider.get_dataframe_summary(earnings_date="2022-02-15"))

    print("\n=== Price Change Test ===")
    start, end, change = provider.calculate_price_change("2021-01-01", "week")
    print(f"Week change from 2021-01-01: {start:.2f} -> {end:.2f} ({change:.2f}%)")

    print("\n=== Code Interpreter Test ===")
    interpreter = CodeInterpreter()
    test_code = """
mean_price = df['close'].mean()
max_price = df['close'].max()
print(f"Mean: ${mean_price:.2f}, Max: ${max_price:.2f}")
"""
    result = interpreter.execute_python_code(test_code, provider.df)
    print(f"Success: {result['success']}")
    print(f"Result: {result['result']}")