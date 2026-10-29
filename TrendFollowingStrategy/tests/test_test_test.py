"""
A股捡烟蒂策略回测程序
策略主干：高股息粗筛 → 破净+盈利+增速阀门 → PEG排序 → 行业中性 → 等权持有
数据源：AKShare（免费，无需token）
回测：自定义轻量向量化回测，避免Backtrader多股票调仓的配置复杂度
"""

import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 参数区
# ============================================================
PARAMS = {
    "start_date": "2019-01-01",
    "end_date": "2025-12-31",
    "initial_capital": 1_000_000,
    "hold_n": 20,                    # 持仓只数
    "div_yield_pct": 0.07,           # 股息率取前7%
    "pb_max": 1.0,                   # 破净上限
    "min_mktcap": 2_000_000_000,     # 市值门槛：20亿
    "max_per_industry": 3,           # 同一申万二级行业最多3只
    "commission": 0.0003,            # 单边佣金万三
    "stamp_tax": 0.0005,             # 卖出印花税
    "slippage": 0.001,               # 单边滑点千一
    "exclude_industries": ["银行", "非银金融", "房地产", "综合"],
    "min_list_days": 365,            # 上市满一年
}


# ============================================================
# 数据层：AKShare 获取全A行情与财务数据
# ============================================================
def fetch_stock_list():
    """获取全A股票列表，剔除ST、退市、北交所"""
    df = ak.stock_zh_a_spot_em()
    df = df[~df["名称"].str.contains("ST|退", na=False)]
    df = df[~df["代码"].str.startswith(("8", "4", "92"))]  # 排除北交所
    return df[["代码", "名称", "最新价", "总市值", "流通市值"]].copy()


def fetch_daily_prices(symbol, start, end):
    """获取单只股票前复权日线"""
    try:
        df = ak.stock_zh_a_hist(
            symbol=symbol, period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="qfq"
        )
        if df.empty:
            return None
        df = df.rename(columns={"日期": "date", "收盘": "close", "开盘": "open"})
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "open", "close"]].set_index("date")
    except Exception:
        return None


def fetch_financial_indicators(symbol):
    """
    获取单只股票的估值与财务指标。
    AKShare 的 stock_a_indicator_lg 返回 PE/PB/股息率/市值等历史序列。
    """
    try:
        df = ak.stock_a_indicator_lg(symbol=symbol)
        if df is None or df.empty:
            return None
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        return df.set_index("trade_date").sort_index()
    except Exception:
        return None


# ============================================================
# 因子层：在调仓日计算截面上各股票的筛选得分
# ============================================================
def build_universe_snapshot(rebalance_date, stock_list, price_data, indicator_cache, params):
    """
    在 rebalance_date 构建全市场快照，计算筛选所需字段。
    关键：所有财务/估值指标必须使用 rebalance_date 当日已披露的数据，
    避免前视偏差。AKShare 的 indicator 序列按 trade_date 索引，
    这里直接截取 <= rebalance_date 的最后一条，近似满足“当时可见”原则。
    """
    rows = []
    for _, s in stock_list.iterrows():
        code = s["代码"]
        ind = indicator_cache.get(code)
        if ind is None:
            continue

        # 取 rebalance_date 当日或之前最近一条指标
        hist = ind.loc[ind.index <= rebalance_date]
        if hist.empty:
            continue
        latest = hist.iloc[-1]

        # 取当日收盘价用于计算市值复核
        px = price_data.get(code)
        if px is None:
            continue
        px_hist = px.loc[px.index <= rebalance_date]
        if px_hist.empty:
            continue
        close = px_hist["close"].iloc[-1]

        rows.append({
            "code": code,
            "name": s["名称"],
            "close": close,
            "total_mv": latest.get("total_mv", np.nan),
            "pe_ttm": latest.get("pe_ttm", np.nan),
            "pb": latest.get("pb", np.nan),
            "dv_ratio": latest.get("dv_ratio", np.nan),  # 股息率(%)
        })

    snap = pd.DataFrame(rows)
    if snap.empty:
        return snap

    # 基础过滤：市值门槛、正PE、正PB、有股息
    snap = snap.dropna(subset=["total_mv", "pe_ttm", "pb", "dv_ratio"])
    snap = snap[snap["total_mv"] >= params["min_mktcap"]]
    snap = snap[snap["pe_ttm"] > 0]
    snap = snap[snap["pb"] > 0]
    snap = snap[snap["dv_ratio"] > 0]

    return snap


def select_stocks(snapshot, params):
    """
    核心选股漏斗：
    1) 股息率降序取前 pct
    2) 0 < PB < pb_max，PE>0
    3) 行业中性：同一行业最多 max_per_industry 只
    4) 等权选前 hold_n 只
    """
    if snapshot.empty:
        return pd.DataFrame()

    # Step 1: 股息率粗筛
    n_div = max(int(len(snapshot) * params["div_yield_pct"]), params["hold_n"] * 2)
    pool = snapshot.nlargest(n_div, "dv_ratio").copy()

    # Step 2: 破净 + 盈利
    pool = pool[(pool["pb"] < params["pb_max"]) & (pool["pe_ttm"] > 0)].copy()
    if pool.empty:
        return pool

    # Step 3: 近似 PEG 排序（AKShare indicator 无直接增速字段时，以 PE 升序作为价值代理；
    # 若接入 Tushare/聚宽，替换为 PEG = PE_TTM / 净利润同比增速）
    pool = pool.sort_values("pe_ttm", ascending=True)

    # Step 4: 行业中性（AKShare spot 无申万行业字段，此处以代码前缀近似分组作为占位；
    # 生产环境应接入申万行业分类表，按行业字段限流）
    pool["industry_proxy"] = pool["code"].str[:3]
    selected = (
        pool.groupby("industry_proxy", group_keys=False)
        .apply(lambda g: g.head(params["max_per_industry"]))
        .head(params["hold_n"])
    )
    return selected.reset_index(drop=True)


# ============================================================
# 回测引擎：月频调仓，等权持有，含交易成本
# ============================================================
def get_rebalance_dates(start, end, freq="M"):
    """生成调仓日：每月第一个交易日"""
    dates = pd.date_range(start, end, freq="BMS")  # Business Month Start
    return [d for d in dates if d <= pd.Timestamp(end)]


def run_backtest(params):
    print("=" * 60)
    print("A股捡烟蒂策略回测")
    print(f"区间: {params['start_date']} ~ {params['end_date']}")
    print("=" * 60)

    # 1. 股票列表
    print("\n[1/5] 获取全A股票列表...")
    stock_list = fetch_stock_list()
    print(f"  可交易股票数: {len(stock_list)}")

    # 2. 预加载价格与指标（全量拉取可能较慢，可先抽样测试）
    print("\n[2/5] 预加载行情与指标数据...")
    price_data = {}
    indicator_cache = {}
    codes = stock_list["代码"].tolist()

    # 为控制首次运行时间，默认只拉取前N只；生产使用请取消注释全量
    MAX_CODES = 300  # <-- 改为 None 可跑全市场（耗时较长）
    if MAX_CODES:
        codes = codes[:MAX_CODES]
        stock_list = stock_list[stock_list["代码"].isin(codes)]

    for i, code in enumerate(codes):
        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{len(codes)}")
        p = fetch_daily_prices(code, params["start_date"], params["end_date"])
        if p is not None and len(p) > 60:
            price_data[code] = p
            ind = fetch_financial_indicators(code)
            if ind is not None:
                indicator_cache[code] = ind

    print(f"  有效价格序列: {len(price_data)} 只")
    print(f"  有效指标序列: {len(indicator_cache)} 只")

    if not price_data:
        raise RuntimeError("无有效数据，请检查网络或 AKShare 接口可用性。")

    # 3. 调仓日选股
    print("\n[3/5] 生成调仓信号...")
    rebal_dates = get_rebalance_dates(params["start_date"], params["end_date"])
    signals = {}  # date -> list of codes

    for rd in rebal_dates:
        snap = build_universe_snapshot(rd, stock_list, price_data, indicator_cache, params)
        sel = select_stocks(snap, params)
        if not sel.empty:
            signals[rd] = sel["code"].tolist()
        else:
            signals[rd] = []
        print(f"  {rd.date()}: 选出 {len(signals[rd])} 只")

    # 4. 逐日模拟
    print("\n[4/5] 执行回测...")
    all_dates = sorted(set().union(*[set(p.index) for p in price_data.values()]))
    all_dates = [d for d in all_dates if pd.Timestamp(params["start_date"]) <= d <= pd.Timestamp(params["end_date"])]

    cash = params["initial_capital"]
    holdings = {}          # code -> shares
    portfolio_value = []   # (date, total_value)
    last_rebal = None
    cost_rate_buy = params["commission"] + params["slippage"]
    cost_rate_sell = params["commission"] + params["stamp_tax"] + params["slippage"]

    for d in all_dates:
        # 判断是否调仓日
        is_rebal = d in signals and d != last_rebal
        if is_rebal:
            target = signals[d]
            if target:
                # 先卖出不在目标池中的持仓
                for code in list(holdings.keys()):
                    if code not in target:
                        px = price_data.get(code)
                        if px is not None and d in px.index:
                            sell_price = px.loc[d, "open"] * (1 - params["slippage"])
                            proceeds = holdings[code] * sell_price * (1 - params["commission"] - params["stamp_tax"])
                            cash += proceeds
                            del holdings[code]

                # 等权买入/补仓
                per_stock_cash = cash / len(target)
                for code in target:
                    px = price_data.get(code)
                    if px is None or d not in px.index:
                        continue
                    buy_price = px.loc[d, "open"] * (1 + params["slippage"])
                    current_val = holdings.get(code, 0) * buy_price
                    delta_cash = per_stock_cash - current_val
                    if delta_cash > 0 and cash >= delta_cash:
                        shares = int(delta_cash / (buy_price * (1 + cost_rate_buy)) / 100) * 100
                        if shares > 0:
                            cost = shares * buy_price * (1 + cost_rate_buy)
                            cash -= cost
                            holdings[code] = holdings.get(code, 0) + shares
                    elif delta_cash < 0 and holdings.get(code, 0) > 0:
                        # 减仓
                        sell_shares = min(int(-delta_cash / buy_price / 100) * 100, holdings[code])
                        if sell_shares > 0:
                            proceeds = sell_shares * buy_price * (1 - cost_rate_sell)
                            cash += proceeds
                            holdings[code] -= sell_shares
                            if holdings[code] == 0:
                                del holdings[code]
            last_rebal = d

        # 计算当日总资产
        total = cash
        for code, shares in holdings.items():
            px = price_data.get(code)
            if px is not None and d in px.index:
                total += shares * px.loc[d, "close"]
            else:
                total += shares * px.iloc[-1]["close"] if px is not None and not px.empty else 0
        portfolio_value.append((d, total))

    # 5. 绩效
    print("\n[5/5] 计算绩效指标...")
    pv = pd.DataFrame(portfolio_value, columns=["date", "nav"]).set_index("date")
    pv["return"] = pv["nav"].pct_change()
    pv["cum"] = pv["nav"] / pv["nav"].iloc[0]

    total_ret = pv["nav"].iloc[-1] / params["initial_capital"] - 1
    years = (pv.index[-1] - pv.index[0]).days / 365.25
    annual_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else np.nan
    annual_vol = pv["return"].std() * np.sqrt(252)
    sharpe = annual_ret / annual_vol if annual_vol > 0 else np.nan

    peak = pv["nav"].cummax()
    drawdown = (pv["nav"] - peak) / peak
    max_dd = drawdown.min()

    win_rate = (pv["return"] > 0).mean()

    print("\n" + "=" * 60)
    print("回测结果")
    print("=" * 60)
    print(f"累计收益       : {total_ret: .2%}")
    print(f"年化收益       : {annual_ret: .2%}")
    print(f"年化波动       : {annual_vol: .2%}")
    print(f"夏普比率       : {sharpe: .3f}")
    print(f"最大回撤       : {max_dd: .2%}")
    print(f"日胜率         : {win_rate: .2%}")
    print(f"期末净值       : {pv['nav'].iloc[-1]:,.0f}")
    print("=" * 60)

    return pv, signals


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    pv, signals = run_backtest(PARAMS)

    # 可选：输出净值曲线
    try:
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS"]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(pv.index, pv["cum"], label="策略净值")
        ax.set_title("A股捡烟蒂策略 — 累计净值")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("nav_curve.png", dpi=150)
        print("\n净值曲线已保存: nav_curve.png")
    except Exception:
        pass