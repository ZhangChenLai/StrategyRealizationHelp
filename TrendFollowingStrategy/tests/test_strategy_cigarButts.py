"""Offline unit tests for the A-share cigar-butt strategy."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.cigar_butt_strategy import CigarButtConfig, CigarButtStrategy


class TestCigarButtStrategy(unittest.TestCase):
	def test_normalize_balance_sheet_uses_report_availability_date(self):
		raw = pd.DataFrame(
			{
				"报告日": ["20220930", "20221231"],
				"流动资产合计": [1000, 1200],
				"负债合计": [100, 200],
				"实收资本(或股本)": [100, 100],
				"更新日期": ["2022-10-25T18:00:00", "2023-03-20T18:00:00"],
			}
		)
		result = CigarButtStrategy.normalize_balance_sheet(raw)
		self.assertEqual(len(result), 2)
		self.assertEqual(result.loc[0, "current_assets"], 1000)
		self.assertEqual(result.loc[0, "available_date"], pd.Timestamp("2022-10-25 18:00:00"))

	def test_screen_does_not_use_unpublished_reports(self):
		financials = pd.DataFrame(
			{
				"report_date": pd.to_datetime(["2022-09-30", "2022-12-31"]),
				"available_date": pd.to_datetime(["2022-10-25", "2023-03-20"]),
				"current_assets": [1000.0, 2000.0],
				"total_liabilities": [100.0, 200.0],
				"shares": [100.0, 100.0],
			}
		)
		raw_prices = pd.Series([5.0], index=pd.to_datetime(["2023-01-03"]))
		result = CigarButtStrategy.screen_stock(financials, raw_prices, pd.Timestamp("2023-01-04"))
		self.assertIsNotNone(result)
		self.assertEqual(result["ncav_per_share"], 9.0)
		self.assertEqual(result["report_date"], pd.Timestamp("2022-09-30"))

	def test_screen_rejects_nonpositive_ncav_or_insufficient_discount(self):
		reports = pd.DataFrame(
			{
				"report_date": pd.to_datetime(["2022-09-30"]),
				"available_date": pd.to_datetime(["2022-10-25"]),
				"current_assets": [100.0],
				"total_liabilities": [100.0],
				"shares": [10.0],
			}
		)
		prices = pd.Series([5.0], index=pd.to_datetime(["2023-01-03"]))
		self.assertIsNone(CigarButtStrategy.screen_stock(reports, prices, pd.Timestamp("2023-01-04")))

	def test_backtest_returns_strategy_and_hs300_metrics(self):
		dates = pd.bdate_range("2023-01-02", "2024-01-10")
		price_dates = pd.DatetimeIndex([pd.Timestamp("2022-12-30")]).append(dates)
		benchmark = pd.Series(np.linspace(3000, 3300, len(dates)), index=dates)
		raw = pd.Series(np.linspace(5, 6, len(price_dates)), index=price_dates)
		adjusted = pd.Series(np.linspace(10, 12, len(price_dates)), index=price_dates)
		financials = pd.DataFrame(
			{
				"report_date": pd.to_datetime(["2022-09-30"]),
				"available_date": pd.to_datetime(["2022-10-25"]),
				"current_assets": [1000.0],
				"total_liabilities": [100.0],
				"shares": [100.0],
			}
		)
		strategy = CigarButtStrategy.__new__(CigarButtStrategy)
		strategy.config = CigarButtConfig(
			start_date="2023-01-01",
			end_date="2024-01-10",
			initial_capital=100_000,
			max_positions=1,
			commission_rate=0,
			stamp_duty_rate=0,
			slippage_rate=0,
		)
		result = strategy.backtest({"000001": raw}, {"000001": adjusted}, {"000001": financials}, benchmark)
		self.assertIn("annual_return_pct", result["strategy_metrics"])
		self.assertIn("max_drawdown_pct", result["strategy_metrics"])
		self.assertIn("sharpe_ratio", result["strategy_metrics"])
		self.assertGreater(result["strategy_metrics"]["annual_return_pct"], 0)
		self.assertGreater(result["benchmark_metrics"]["annual_return_pct"], 0)
		self.assertEqual(len(result["holdings"]), 2)


if __name__ == "__main__":
	unittest.main()
