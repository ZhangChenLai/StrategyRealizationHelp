"""Run the A-share NCAV cigar-butt strategy with AkShare data."""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cigar_butt_strategy import CigarButtConfig, CigarButtStrategy


def load_symbols(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    frame = pd.read_csv(path, dtype=str) if Path(path).suffix.lower() == ".csv" else None
    if frame is not None:
        column = next((name for name in ("symbol", "code", "代码", "股票代码") if name in frame.columns), frame.columns[0])
        values = frame[column].dropna().astype(str).tolist()
    else:
        values = Path(path).read_text(encoding="utf-8-sig").replace(",", "\n").splitlines()
    return [value.strip().lower()[-6:].zfill(6) for value in values if value.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="A股捡烟蒂策略（NCAV）回测，对比沪深300")
    parser.add_argument("--start-date", default="2018-01-01", help="回测开始日期 YYYY-MM-DD")
    parser.add_argument("--end-date", default="2025-12-31", help="回测结束日期 YYYY-MM-DD")
    parser.add_argument("--initial-capital", type=float, default=100000, help="初始资金，元")
    parser.add_argument("--discount", type=float, default=2 / 3, help="买入价格/每股NCAV上限，默认2/3")
    parser.add_argument("--max-positions", type=int, default=20, help="最多持仓只数")
    parser.add_argument("--max-universe", type=int, default=300, help="当前A股候选池上限；默认按当前总市值从小到大截取")
    parser.add_argument("--symbols-file", help="可选股票代码文件（CSV或每行一个代码），优先于当前A股列表")
    parser.add_argument("--risk-free-rate", type=float, default=0.0, help="夏普率使用的年化无风险利率")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "cigar_butt"), help="报告和曲线输出目录")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.max_positions <= 0 or not 0 < args.discount <= 1:
        parser.error("--max-positions必须为正数，--discount须在(0, 1]内")

    config = CigarButtConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        initial_capital=args.initial_capital,
        discount_to_ncav=args.discount,
        max_positions=args.max_positions,
        max_universe=args.max_universe,
        risk_free_rate=args.risk_free_rate,
    )
    strategy = CigarButtStrategy(config)
    symbols = load_symbols(args.symbols_file)
    result = strategy.run(symbols=symbols)

    print("\n捡烟蒂策略 / 沪深300基准")
    print(f"区间: {result['data_start']} 至 {result['data_end']} | 候选股票: {result['candidate_count']}")
    print(f"NCAV买入条件: 股价 <= {config.discount_to_ncav:.2%} × 每股NCAV | 年度调仓 | 最多持仓 {config.max_positions} 只")
    for label, metrics in (("策略", result["strategy_metrics"]), ("沪深300", result["benchmark_metrics"])):
        print(f"\n{label}")
        print(f"  年化收益率: {metrics['annual_return_pct']:+.2f}%")
        print(f"  最大回撤率: {metrics['max_drawdown_pct']:.2f}%")
        print(f"  夏普率:     {metrics['sharpe_ratio']:.3f}")
        print(f"  区间总收益: {metrics['total_return_pct']:+.2f}%")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result["equity_curve"].to_csv(output_dir / "equity_curve.csv", encoding="utf-8-sig", index_label="date")
    result["holdings"].to_csv(output_dir / "holdings.csv", encoding="utf-8-sig", index=False)
    metrics_frame = pd.DataFrame([result["strategy_metrics"], result["benchmark_metrics"]], index=["strategy", "HS300"])
    metrics_frame.to_csv(output_dir / "metrics.csv", encoding="utf-8-sig", index_label="portfolio")
    print(f"\n结果已保存至: {output_dir}")
    print("注意：AkShare当前A股列表不包含历史成分变化/退市股，存在幸存者偏差；财务数据历史修订也可能造成偏差。")
    print("本回测用于研究，不构成投资建议；未建模涨跌停无法成交、整手限制、停牌冲击及个股股息税差异。")


if __name__ == "__main__":
    main()
