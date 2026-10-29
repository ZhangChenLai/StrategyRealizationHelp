"""A-share cigar-butt (NCAV) strategy and benchmark backtest using AkShare."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CigarButtConfig:
    """Strategy and portfolio assumptions."""

    start_date: str = "2018-01-01"
    end_date: str = "2025-12-31"
    initial_capital: float = 100_000.0
    discount_to_ncav: float = 2.0 / 3.0
    max_positions: int = 20
    max_universe: int = 300
    commission_rate: float = 0.0003
    stamp_duty_rate: float = 0.0005
    slippage_rate: float = 0.001
    risk_free_rate: float = 0.0
    benchmark_symbol: str = "000300"

class CigarButtStrategy:
    """Annual NCAV screen and equal-weight buy-and-hold portfolio backtest.

    NCAV is current assets less total liabilities. A stock qualifies when the
    last published NCAV per share is positive and its raw close is no more than
    ``discount_to_ncav`` times NCAV per share.
    """

    def __init__(self, config: Optional[CigarButtConfig] = None, cache_dir: Optional[Path] = None):
        self.config = config or CigarButtConfig()
        self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[1] / "data" / "cache" / "cigar_butt"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            import akshare as ak
        except ImportError as exc:
            raise ImportError("请先安装 AkShare：pip install akshare") from exc
        self.ak = ak

    @staticmethod
    def _find_column(frame: pd.DataFrame, options: Sequence[str]) -> Optional[str]:
        normalized = {str(column).strip().lower(): column for column in frame.columns}
        for option in options:
            if option.lower() in normalized:
                return normalized[option.lower()]
        return None

    @classmethod
    def normalize_balance_sheet(cls, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalize Sina balance-sheet records; unknown schemas fail closed."""
        if frame.empty:
            return pd.DataFrame(columns=["report_date", "available_date", "current_assets", "total_liabilities", "shares"])

        report_col = cls._find_column(frame, ("报告日", "报告日期", "REPORT_DATE"))
        assets_col = cls._find_column(frame, ("流动资产合计", "流动资产", "CURRENT_ASSETS"))
        liabilities_col = cls._find_column(frame, ("负债合计", "负债总计", "TOTAL_LIABILITIES"))
        shares_col = cls._find_column(frame, ("股本", "实收资本", "实收资本(或股本)", "TOTAL_SHARES"))
        available_col = cls._find_column(frame, ("公告日期", "实际披露", "更新日期", "NOTICE_DATE"))
        required = {"report date": report_col, "current assets": assets_col,
                    "total liabilities": liabilities_col, "shares": shares_col}
        missing = [label for label, column in required.items() if column is None]
        if missing:
            raise ValueError(f"AkShare资产负债表缺少字段: {', '.join(missing)}; 当前字段={list(frame.columns)}")

        result = pd.DataFrame({
            "report_date": pd.to_datetime(frame[report_col].astype(str), errors="coerce"),
            "current_assets": pd.to_numeric(frame[assets_col], errors="coerce"),
            "total_liabilities": pd.to_numeric(frame[liabilities_col], errors="coerce"),
            "shares": pd.to_numeric(frame[shares_col], errors="coerce"),
        })
        if available_col is not None:
            result["available_date"] = pd.to_datetime(frame[available_col], errors="coerce")
        else:
            # Conservative fallback: assume 120 days to publication when the API
            # supplies only the accounting period, not its release date.
            result["available_date"] = result["report_date"] + pd.Timedelta(days=120)
        result = result.dropna(subset=["report_date", "current_assets", "total_liabilities", "shares"])
        result = result[(result["current_assets"] > 0) & (result["shares"] > 0)]
        return result.sort_values(["available_date", "report_date"]).reset_index(drop=True)

    @classmethod
    def screen_stock(
        cls,
        financials: pd.DataFrame,
        raw_prices: pd.Series,
        as_of: pd.Timestamp,
        discount_to_ncav: float = 2.0 / 3.0,
    ) -> Optional[Dict[str, float]]:
        """Return the point-in-time NCAV screen result for a single stock."""
        as_of = pd.Timestamp(as_of)
        known = financials[
            (financials["available_date"] <= as_of)
            & (financials["report_date"] <= as_of)
        ]
        prices = raw_prices.loc[raw_prices.index <= as_of].dropna()
        if known.empty or prices.empty:
            return None
        report = known.iloc[-1]
        close = float(prices.iloc[-1])
        ncav = float(report["current_assets"] - report["total_liabilities"])
        ncav_per_share = ncav / float(report["shares"])
        if ncav_per_share <= 0 or close <= 0 or close > discount_to_ncav * ncav_per_share:
            return None
        return {
            "close": close,
            "ncav": ncav,
            "ncav_per_share": ncav_per_share,
            "price_to_ncav_per_share": close / ncav_per_share,
            "report_date": report["report_date"],
            "available_date": report["available_date"],
        }

    @staticmethod
    def _normalize_price_frame(frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series(dtype=float)
        date_col = CigarButtStrategy._find_column(frame, ("日期", "date", "交易日期"))
        close_col = CigarButtStrategy._find_column(frame, ("收盘", "close", "收盘价"))
        if date_col is None or close_col is None:
            raise ValueError(f"AkShare行情数据字段不符合预期: {list(frame.columns)}")
        values = pd.Series(
            pd.to_numeric(frame[close_col], errors="coerce").to_numpy(),
            index=pd.to_datetime(frame[date_col], errors="coerce"),
            dtype=float,
        ).dropna()
        values = values[~values.index.isna()]
        return values[~values.index.duplicated(keep="last")].sort_index()

    def fetch_universe(self, max_universe: Optional[int] = None) -> List[str]:
        """Get the current A-share list through Sina-backed AkShare, not Eastmoney."""
        frame = self.ak.stock_zh_a_spot()
        code_col = self._find_column(frame, ("代码", "股票代码", "symbol"))
        name_col = self._find_column(frame, ("名称", "股票简称", "name"))
        if code_col is None:
            raise ValueError("AkShare当前A股列表中没有找到股票代码字段")
        frame = frame.copy()
        frame["_market_code"] = frame[code_col].astype(str).str.lower().str.strip()
        frame = frame[frame["_market_code"].str.startswith(("sh", "sz"))]
        frame["_code"] = frame["_market_code"].str[-6:]
        frame = frame[frame["_code"].str.fullmatch(r"\d{6}", na=False)]
        frame = frame[frame["_code"].str.startswith(
            ("000", "001", "002", "003", "300", "301", "302", "600", "601", "603", "605", "688")
        )]
        if name_col is not None:
            frame = frame[~frame[name_col].astype(str).str.contains(r"ST|退", case=False, na=False)]
        frame = frame.sort_values("_code").drop_duplicates("_code")
        limit = max_universe if max_universe is not None else self.config.max_universe
        if limit > 0:
            # Sina's all-A-share snapshot has no market-cap field. Sample evenly
            # across its sorted code list instead of silently favoring one end.
            positions = np.linspace(0, len(frame) - 1, num=min(limit, len(frame)), dtype=int)
            frame = frame.iloc[positions]
        codes = frame["_code"].drop_duplicates().tolist()
        if not codes:
            raise ValueError("AkShare当前A股列表未返回有效股票代码")
        logger.info("候选A股数量: %s", len(codes))
        return codes

    def _cache_path(self, code: str, suffix: str) -> Path:
        return self.cache_dir / f"{code}_{suffix}.csv"

    def fetch_stock_prices(self, code: str) -> Tuple[pd.Series, pd.Series]:
        """Fetch raw closes for valuation and hfq closes for return calculation."""
        start = (pd.Timestamp(self.config.start_date) - pd.Timedelta(days=15)).strftime("%Y%m%d")
        end = pd.Timestamp(self.config.end_date).strftime("%Y%m%d")
        output = []
        market_code = f"sh{code}" if code.startswith(("5", "6", "9")) else f"sz{code}"
        for adjustment, label in (("", "raw"), ("hfq", "hfq")):
            cache_file = self._cache_path(code, f"{label}_{start}_{end}")
            if cache_file.exists():
                frame = pd.read_csv(cache_file)
            else:
                frame = self.ak.stock_zh_a_daily(
                    symbol=market_code, start_date=start, end_date=end, adjust=adjustment
                )
                if frame.empty:
                    output.append(pd.Series(dtype=float))
                    continue
                frame.to_csv(cache_file, index=False, encoding="utf-8-sig")
            output.append(self._normalize_price_frame(frame))
        return output[0], output[1]

    def fetch_financials(self, code: str) -> pd.DataFrame:
        cache_file = self._cache_path(code, "balance_sheet")
        if cache_file.exists():
            return pd.read_csv(cache_file, parse_dates=["report_date", "available_date"])
        market_code = f"sh{code}" if code.startswith(("5", "6", "9")) else f"sz{code}"
        frame = self.ak.stock_financial_report_sina(stock=market_code, symbol="资产负债表")
        normalized = self.normalize_balance_sheet(frame)
        normalized.to_csv(cache_file, index=False, encoding="utf-8-sig")
        return normalized

    def fetch_benchmark(self) -> pd.Series:
        start = (pd.Timestamp(self.config.start_date) - pd.Timedelta(days=15)).strftime("%Y%m%d")
        end = pd.Timestamp(self.config.end_date).strftime("%Y%m%d")
        # Sina's history endpoint avoids the Eastmoney endpoint's intermittent
        # network failures; Tencent is a second non-Eastmoney provider fallback.
        try:
            market_prefix = "sh" if self.config.benchmark_symbol.startswith("000") else "sz"
            frame = self.ak.stock_zh_index_daily(symbol=f"{market_prefix}{self.config.benchmark_symbol}")
        except Exception as sina_error:
            logger.warning("Sina指数数据获取失败，改用腾讯指数接口: %s", sina_error)
            frame = self.ak.stock_zh_index_daily_tx(
                symbol=f"{market_prefix}{self.config.benchmark_symbol}",
                start_date=start,
                end_date=end,
            )
        benchmark = self._normalize_price_frame(frame)
        benchmark = benchmark.loc[(benchmark.index >= pd.Timestamp(start)) & (benchmark.index <= pd.Timestamp(end))]
        if benchmark.empty:
            raise ValueError("沪深300指数历史数据为空")
        return benchmark

    @staticmethod
    def _metric_set(equity: pd.Series, daily_returns: pd.Series, risk_free_rate: float) -> Dict[str, float]:
        elapsed_days = max((equity.index[-1] - equity.index[0]).days, 1)
        years = elapsed_days / 365.25
        total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        annual_return = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
        drawdown = equity / equity.cummax() - 1.0
        excess = daily_returns - risk_free_rate / 252.0
        volatility = float(daily_returns.std(ddof=1) * np.sqrt(252)) if len(daily_returns) > 1 else 0.0
        sharpe = float(excess.mean() / daily_returns.std(ddof=1) * np.sqrt(252)) if len(daily_returns) > 1 and daily_returns.std(ddof=1) > 0 else 0.0
        return {
            "total_return_pct": total_return * 100,
            "annual_return_pct": annual_return * 100,
            "max_drawdown_pct": float(drawdown.min() * 100),
            "sharpe_ratio": sharpe,
            "annual_volatility_pct": volatility * 100,
        }

    def backtest(
        self,
        raw_prices: Dict[str, pd.Series],
        adjusted_prices: Dict[str, pd.Series],
        financials: Dict[str, pd.DataFrame],
        benchmark: pd.Series,
    ) -> Dict[str, Any]:
        """Run yearly rebalance simulation on supplied price/fundamental histories."""
        start = pd.Timestamp(self.config.start_date)
        end = pd.Timestamp(self.config.end_date)
        benchmark = benchmark.loc[(benchmark.index >= start) & (benchmark.index <= end)].dropna().sort_index()
        if len(benchmark) < 2:
            raise ValueError("沪深300数据不足，至少需要两个交易日")
        dates = benchmark.index
        symbols = sorted(set(raw_prices) & set(adjusted_prices) & set(financials))
        price_panel = pd.DataFrame({
            symbol: adjusted_prices[symbol].reindex(dates).ffill()
            for symbol in symbols
        }, index=dates)
        raw_panel = pd.DataFrame({
            symbol: raw_prices[symbol].sort_index()
            for symbol in symbols
        })

        target_weights = pd.DataFrame(0.0, index=dates, columns=symbols)
        holdings_records: List[Dict[str, Any]] = []
        available_financials = {
            symbol: financials[symbol].loc[
                (financials[symbol]["available_date"] <= end)
                & (financials[symbol]["report_date"] <= end)
            ]
            for symbol in symbols
        }
        for year in sorted(set(dates.year)):
            rebalance_date = dates[dates.year == year][0]
            as_of = rebalance_date - pd.Timedelta(days=1)
            screened: List[Tuple[str, Dict[str, Any]]] = []
            for symbol in symbols:
                series = raw_panel[symbol].dropna()
                details = self.screen_stock(
                    available_financials[symbol], series, as_of, self.config.discount_to_ncav
                )
                if details is not None:
                    screened.append((symbol, details))
            screened.sort(key=lambda item: item[1]["price_to_ncav_per_share"])
            selected = screened[: self.config.max_positions]
            target_weights.loc[rebalance_date:, :] = 0.0
            if selected:
                weight = 1.0 / len(selected)
                target_weights.loc[rebalance_date:, [symbol for symbol, _ in selected]] = weight
            for symbol, details in selected:
                holdings_records.append({"rebalance_date": rebalance_date, "symbol": symbol, **details})
            logger.info("%s年调仓日%s：筛出%d只，持有%d只", year, rebalance_date.date(), len(screened), len(selected))

        stock_returns = price_panel.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        prior_weights = target_weights.shift(1).fillna(0.0)
        weight_changes = target_weights.sub(target_weights.shift(1).fillna(0.0))
        buy_turnover = weight_changes.clip(lower=0.0).sum(axis=1)
        sell_turnover = -weight_changes.clip(upper=0.0).sum(axis=1)
        buy_cost = self.config.commission_rate + self.config.slippage_rate
        sell_cost = buy_cost + self.config.stamp_duty_rate
        trading_cost = buy_turnover * buy_cost + sell_turnover * sell_cost
        strategy_returns = (prior_weights * stock_returns).sum(axis=1) - trading_cost

        benchmark_returns = benchmark.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        benchmark_returns.iloc[0] = 0.0
        strategy_equity = self.config.initial_capital * (1.0 + strategy_returns).cumprod()
        benchmark_equity = self.config.initial_capital * (1.0 + benchmark_returns).cumprod()
        equity = pd.DataFrame({
            "strategy_equity": strategy_equity,
            "benchmark_equity": benchmark_equity,
            "strategy_return": strategy_returns,
            "benchmark_return": benchmark_returns,
        })
        return {
            "strategy_metrics": self._metric_set(strategy_equity, strategy_returns, self.config.risk_free_rate),
            "benchmark_metrics": self._metric_set(benchmark_equity, benchmark_returns, self.config.risk_free_rate),
            "equity_curve": equity,
            "holdings": pd.DataFrame(holdings_records),
            "candidate_count": len(symbols),
        }

    def run(self, symbols: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Fetch AkShare data and run the backtest."""
        universe = (
            [str(code).strip().lower()[-6:].zfill(6) for code in symbols]
            if symbols
            else self.fetch_universe()
        )
        raw_prices: Dict[str, pd.Series] = {}
        adjusted_prices: Dict[str, pd.Series] = {}
        financials: Dict[str, pd.DataFrame] = {}
        for index, code in enumerate(universe, start=1):
            try:
                raw, adjusted = self.fetch_stock_prices(code)
                balance_sheet = self.fetch_financials(code)
                if not raw.empty and not adjusted.empty and not balance_sheet.empty:
                    raw_prices[code] = raw
                    adjusted_prices[code] = adjusted
                    financials[code] = balance_sheet
            except Exception as exc:
                logger.warning("跳过%s，AkShare数据获取/解析失败: %s", code, exc)
            if index % 20 == 0:
                logger.info("已处理%d/%d只股票", index, len(universe))
            # Keep within the data providers' fair-use expectations.
            time.sleep(0.5)
        if not raw_prices:
            raise ValueError("没有获取到可用于回测的股票数据")
        benchmark = self.fetch_benchmark()
        result = self.backtest(raw_prices, adjusted_prices, financials, benchmark)
        result["data_start"] = str(result["equity_curve"].index.min().date())
        result["data_end"] = str(result["equity_curve"].index.max().date())
        return result
