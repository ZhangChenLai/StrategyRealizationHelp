"""比较沪油、WTI 与布伦特原油的历史走势。

运行前安装依赖：pip install akshare yfinance pandas numpy matplotlib
执行：python tests/test_crud_oil.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class Comparison:
	name: str
	l1_norm: float
	infinity_norm: float
	price_correlation: float
	return_correlation: float


TICKERS = {
	"沪油近月 (SC)": ("akshare_monthly", "SC"),
	"WTI (CL=F)": ("yfinance", "CL=F"),
	"布油 (BZ=F)": ("yfinance", "BZ=F"),
}
USD_PRICED_MARKETS = {"WTI (CL=F)", "布油 (BZ=F)"}
USD_CNY_TICKER = "USDCNY=X"
SHANGHAI_CONTRACT_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "oil_monthly_contracts"


def _front_month_contract(trading_month: pd.Period) -> tuple[str, pd.Period]:
	"""返回某交易月对应的下一交割月合约代码及交割月份。"""
	delivery_month = trading_month + 1
	contract = f"SC{delivery_month.year % 100:02d}{delivery_month.month:02d}"
	return contract, delivery_month


def _load_shanghai_monthly_continuous(ak, start: str, end: str) -> pd.Series:
	"""按月拼接沪油近月合约，避免使用持仓量切换的 SC0 主力连续序列。

	每个自然月固定使用下一交割月的真实合约（例如 2021 年 1 月使用
	SC2102），在月初切换；单月原始行情会缓存，当前近月合约每次刷新。
	"""
	start_date = pd.Timestamp(start).normalize()
	end_date = pd.Timestamp(end).normalize()
	if start_date > end_date:
		raise ValueError("开始日期不能晚于结束日期。")

	SHANGHAI_CONTRACT_CACHE.mkdir(parents=True, exist_ok=True)
	first_month = start_date.to_period("M")
	last_month = end_date.to_period("M")
	current_trading_month = pd.Timestamp.today().to_period("M")
	monthly_series = []

	for trading_month in pd.period_range(first_month, last_month, freq="M"):
		contract, delivery_month = _front_month_contract(trading_month)
		cache_file = SHANGHAI_CONTRACT_CACHE / f"{contract}.csv"
		refresh = trading_month == current_trading_month
		if cache_file.exists() and not refresh:
			data = pd.read_csv(cache_file)
		else:
			try:
				data = ak.futures_zh_daily_sina(symbol=contract)
			except Exception as exc:
				raise RuntimeError(f"未能从 AkShare 下载沪油合约 {contract}。") from exc
			if data.empty:
				raise RuntimeError(f"AkShare 未返回沪油合约 {contract} 行情。")
			data.to_csv(cache_file, index=False)
			time.sleep(0.1)

		data["date"] = pd.to_datetime(data["date"], errors="coerce")
		data["close"] = pd.to_numeric(data["close"], errors="coerce")
		trading_start = trading_month.start_time
		trading_end = delivery_month.start_time
		close = data.set_index("date")["close"]
		close = close.loc[
			(close.index >= max(trading_start, start_date))
			& (close.index < min(trading_end, end_date + pd.Timedelta(days=1)))
		].dropna()
		if close.empty:
			raise RuntimeError(f"沪油近月合约 {contract} 在 {trading_month} 没有可用行情。")
		monthly_series.append(close)

	prices = pd.concat(monthly_series).sort_index()
	prices = prices[~prices.index.duplicated(keep="last")]
	prices.name = "沪油近月 (SC)"
	return prices


def _convert_usd_prices_to_cny(prices: pd.DataFrame, usd_cny: pd.Series) -> pd.DataFrame:
	"""按各交易日 USD/CNY 收盘汇率把美元计价油价换算成人民币。"""
	if usd_cny.empty:
		raise ValueError("USD/CNY 汇率序列为空，无法换算国际油价。")
	rates = pd.to_numeric(usd_cny, errors="coerce").dropna().sort_index()
	matched_rates = rates.reindex(prices.index, method="ffill")
	if matched_rates.isna().any():
		first_missing = matched_rates[matched_rates.isna()].index[0].date()
		raise ValueError(f"缺少 {first_missing} 及之前可用的 USD/CNY 汇率。")

	converted = prices.copy()
	for market in USD_PRICED_MARKETS.intersection(converted.columns):
		converted[market] = converted[market] * matched_rates
	return converted


def load_prices(start: str = "2021-01-01", end: str | None = None) -> pd.DataFrame:
	"""下载原油近月收盘价，按日汇率统一换算成人民币后对齐。"""
	try:
		import yfinance as yf
	except ImportError as exc:
		raise RuntimeError("请先安装 yfinance：pip install yfinance") from exc
	try:
		import akshare as ak
	except ImportError as exc:
		raise RuntimeError("请先安装 akshare：pip install akshare") from exc

	end = end or date.today().isoformat()
	series = {}
	for label, (source, ticker) in TICKERS.items():
		if source == "akshare_monthly":
			close = _load_shanghai_monthly_continuous(ak, start, end)
		else:
			data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
			if data.empty:
				raise RuntimeError(f"未能从 Yahoo Finance 下载 {label}（{ticker}）行情，请检查代码或网络连接。")
			close = data["Close"]
			if isinstance(close, pd.DataFrame):
				close = close.iloc[:, 0]
		if close.empty:
			raise RuntimeError(f"{label}（{ticker}）在 {start} 至 {end} 期间没有行情数据。")
		series[label] = close.rename(label)

	prices = pd.concat(series.values(), axis=1, sort=False).sort_index().dropna()
	if prices.empty:
		raise RuntimeError("三组行情没有共同交易日期，无法比较。")

	fx_data = yf.download(USD_CNY_TICKER, start=start, end=end, auto_adjust=False, progress=False)
	if fx_data.empty:
		raise RuntimeError(f"未能从 Yahoo Finance 下载 {USD_CNY_TICKER} 历史汇率。")
	usd_cny = fx_data["Close"]
	if isinstance(usd_cny, pd.DataFrame):
		usd_cny = usd_cny.iloc[:, 0]
	prices = _convert_usd_prices_to_cny(prices, usd_cny)
	return prices.dropna()


def compare(prices: pd.DataFrame) -> tuple[pd.DataFrame, list[Comparison]]:
	"""将价格转换为起点为 0 的累计收益走势，再计算 L1/L∞ 差额范数。

	两个市场的报价单位不同，因此不直接相减原始价格。范数是对齐日期上
	两条累计收益曲线差值的范数；相关系数分别基于价格及日收益计算。
	"""
	if prices.shape[1] < 3 or len(prices) < 2:
		raise ValueError("至少需要三列市场价格及两个共同交易日。")
	returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
	if returns.empty:
		raise ValueError("无法从输入价格计算有效收益率。")

	trends = (1 + returns).cumprod()
	trends = trends.div(trends.iloc[0]).sub(1)
	results = []
	for left_index, left in enumerate(prices.columns):
		for right in prices.columns[left_index + 1:]:
			delta = (trends[left] - trends[right]).dropna().to_numpy()
			results.append(
				Comparison(
					name=f"{left} vs {right}",
					l1_norm=float(np.linalg.norm(delta, ord=1)),
					infinity_norm=float(np.linalg.norm(delta, ord=np.inf)),
					price_correlation=float(prices[left].corr(prices[right])),
					return_correlation=float(returns[left].corr(returns[right])),
				)
			)
	return trends, results


def plot_results(prices: pd.DataFrame, trends: pd.DataFrame, results: list[Comparison]) -> None:
	fig, (ax_price, ax_trend) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
	# 所有价格均已统一为人民币/桶，国际油价按对应交易日 USD/CNY 汇率换算。
	for column in prices:
		ax_price.plot(prices.index, prices[column], label=column)
	ax_price.set_title("沪油近月与国际原油价格走势（按日汇率折算）")
	ax_price.set_ylabel("价格（人民币/桶；WTI、布油按 USD/CNY 换算）")
	ax_price.legend()
	ax_price.grid(True, alpha=0.3)

	for column in trends:
		ax_trend.plot(trends.index, trends[column] * 100, label=column)
	ax_trend.set_title("共同交易日累计收益走势（基期归一化）")
	ax_trend.set_ylabel("累计收益 (%)")
	ax_trend.set_xlabel("日期")
	ax_trend.legend()
	ax_trend.grid(True, alpha=0.3)
	fig.tight_layout()

	print("\n原油品种两两走势差额及相关系数")
	print("L1/L∞：累计收益曲线差值的范数；相关系数分别为价格水平/日收益率。")
	print(f"{'比较':<32} {'L1':>12} {'L∞':>12} {'价格相关':>12} {'收益相关':>12}")
	for item in results:
		print(
			f"{item.name:<32} {item.l1_norm:>12.6f} {item.infinity_norm:>12.6f} "
			f"{item.price_correlation:>12.4f} {item.return_correlation:>12.4f}"
		)
	plt.show()


def test_compare_returns_finite_metrics() -> None:
	"""轻量验证范数与相关系数计算可用于历史价格序列。"""
	index = pd.date_range("2024-01-01", periods=4, freq="D")
	prices = pd.DataFrame(
		{"沪油": [100, 102, 101, 105], "WTI": [70, 71, 72, 74], "布油": [80, 81, 80, 83]},
		index=index,
	)
	_, results = compare(prices)
	assert len(results) == 3
	assert any("WTI vs 布油" in result.name for result in results)
	assert all(np.isfinite(value) for result in results for value in (
		result.l1_norm, result.infinity_norm, result.price_correlation, result.return_correlation
	))


def test_usd_prices_use_each_days_exchange_rate() -> None:
	index = pd.date_range("2024-01-01", periods=3, freq="D")
	prices = pd.DataFrame(
		{"沪油近月 (SC)": [500.0, 501.0, 502.0], "WTI (CL=F)": [70.0, 71.0, 72.0], "布油 (BZ=F)": [80.0, 81.0, 82.0]},
		index=index,
	)
	# 中间交易日缺少汇率时，使用最近一次已公布汇率。
	usd_cny = pd.Series([6.5, 6.6], index=[index[0], index[2]])
	converted = _convert_usd_prices_to_cny(prices, usd_cny)
	assert np.isclose(converted.loc[index[0], "WTI (CL=F)"], 455.0)
	assert np.isclose(converted.loc[index[1], "WTI (CL=F)"], 71.0 * 6.5)
	assert np.isclose(converted.loc[index[2], "WTI (CL=F)"], 475.2)
	assert np.isclose(converted.loc[index[0], "布油 (BZ=F)"], 520.0)
	assert np.isclose(converted.loc[index[2], "布油 (BZ=F)"], 541.2)
	assert converted["沪油近月 (SC)"].tolist() == [500.0, 501.0, 502.0]
	assert prices["WTI (CL=F)"].tolist() == [70.0, 71.0, 72.0]


def test_front_month_contract_rolls_by_calendar_month() -> None:
	assert _front_month_contract(pd.Period("2021-01", freq="M")) == ("SC2102", pd.Period("2021-02", freq="M"))
	assert _front_month_contract(pd.Period("2021-11", freq="M")) == ("SC2112", pd.Period("2021-12", freq="M"))


if __name__ == "__main__":
	market_prices = load_prices()
	cumulative_trends, comparisons = compare(market_prices)
	plot_results(market_prices, cumulative_trends, comparisons)
