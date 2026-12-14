#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Panel fixed-effects comparison of market beta: A-share banks vs technology.

Data: Sina daily quotes via akshare (ak.stock_zh_a_daily for stocks with
forward-adjusted prices, ak.stock_zh_index_daily for the CSI 300 index).
East Money endpoints are deliberately not used because they rate-limit
aggressively.

Method: for each phase and each sector, estimate

    ret ~ 1 + ret_market + EntityEffects

with PanelOLS and entity-clustered standard errors, then compare the market
beta (coefficient on ret_market) across the four sector x phase cells.

Outputs: output/beta_comparison.csv and output/beta_comparison.png

Usage:
    python3 analysis.py
"""

from __future__ import annotations

import socket
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import akshare as ak
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")
socket.setdefaulttimeout(20)  # Sina occasionally stalls; do not hang forever

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"

START = "2026-04-01"
END = "2026-12-01"
MARKET_SYMBOL = "sh000300"
MIN_PHASE_OBS = 40          # minimum trading days on each side of the split
REQUEST_PAUSE = 0.4         # seconds between Sina requests
MAX_RETRIES = 3

BANKS = [
    ("601398", "ICBC"),
    ("601939", "CCB"),
    ("601288", "ABC"),
    ("601988", "BOC"),
    ("600036", "CMB"),
    ("601166", "Industrial Bank"),
    ("600000", "SPDB"),
    ("002142", "Bank of Ningbo"),
]

TECH = [
    ("002415", "Hikvision"),
    ("000725", "BOE Technology"),
    ("603501", "Will Semiconductor"),
    ("002230", "iFlytek"),
    ("300059", "East Money"),
    ("688981", "SMIC"),
]

# Used only when a primary ticker cannot be fetched (e.g. STAR-market 688 codes).
TECH_FALLBACKS = [
    ("000063", "ZTE"),
    ("002475", "Luxshare Precision"),
    ("600703", "Sanan Optoelectronics"),
    ("600588", "Yonyou Network"),
]

TECH_TARGET = len(TECH)


def log(message: str) -> None:
    print(message, flush=True)


def sina_symbol(code: str) -> str:
    return ("sh" if code.startswith(("6", "9")) else "sz") + code


def fetch_stock_close(code: str) -> pd.Series | None:
    """Daily close from Sina (forward-adjusted, falling back to raw prices)."""
    last_error = None
    for adjust in ("qfq", ""):
        for attempt in range(MAX_RETRIES):
            try:
                frame = ak.stock_zh_a_daily(symbol=sina_symbol(code),
                                            start_date=START.replace("-", ""),
                                            end_date=END.replace("-", ""),
                                            adjust=adjust)
                if frame is None or frame.empty:
                    raise ValueError("empty response")
                frame["date"] = pd.to_datetime(frame["date"])
                frame = frame[(frame["date"] >= START) & (frame["date"] <= END)]
                if frame.empty:
                    raise ValueError("no rows in sample window")
                series = frame.set_index("date")["close"].astype(float).sort_index()
                series.name = code
                if adjust == "":
                    log(f"  ~ {code}: forward-adjusted prices unavailable, using raw closes")
                return series
            except Exception as exc:  # noqa: BLE001 - network/upstream errors vary
                last_error = exc
                time.sleep(1.0 * (attempt + 1))
    log(f"  ! {code}: could not fetch ({last_error})")
    return None


def fetch_index_close(symbol: str) -> pd.Series:
    for attempt in range(MAX_RETRIES):
        try:
            frame = ak.stock_zh_index_daily(symbol=symbol)
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame[(frame["date"] >= START) & (frame["date"] <= END)]
            series = frame.set_index("date")["close"].astype(float).sort_index()
            series.name = "market"
            return series
        except Exception as exc:  # noqa: BLE001
            time.sleep(1.5 * (attempt + 1))
            last_error = exc
    raise SystemExit(f"failed to fetch index {symbol}: {last_error}")


def collect_universe() -> tuple[dict, dict, dict, pd.Series]:
    """Fetch closes for all selected tickers plus the market index."""
    names = {}
    closes = {}

    log("Fetching bank stocks from Sina ...")
    for code, name in BANKS:
        series = fetch_stock_close(code)
        time.sleep(REQUEST_PAUSE)
        if series is None:
            raise SystemExit(f"bank ticker {code} could not be fetched; aborting")
        closes[code] = series
        names[code] = name
        log(f"  fetched {code} {name} ({len(series)} days)")

    log("Fetching technology stocks from Sina ...")
    tech = []
    for code, name in TECH:
        series = fetch_stock_close(code)
        time.sleep(REQUEST_PAUSE)
        if series is None:
            log(f"  - {code} unavailable, will substitute from fallback list")
            continue
        closes[code] = series
        names[code] = name
        tech.append(code)
        log(f"  fetched {code} {name} ({len(series)} days)")

    for code, name in TECH_FALLBACKS:
        if len(tech) >= TECH_TARGET:
            break
        series = fetch_stock_close(code)
        time.sleep(REQUEST_PAUSE)
        if series is None:
            continue
        log(f"  + substituted fallback {code} ({name})")
        closes[code] = series
        names[code] = name
        tech.append(code)

    if len(tech) < 6:
        raise SystemExit(f"only {len(tech)} technology tickers available; need at least 6")

    log("Fetching CSI 300 index from Sina ...")
    market = fetch_index_close(MARKET_SYMBOL)

    bank_codes = [c for c, _ in BANKS if c in closes]
    return {"bank": bank_codes, "tech": tech}, names, closes, market


def detect_split(rets: pd.DataFrame, bank_codes: list, tech_codes: list):
    """Locate a style switch from the relative strength of equal-weight baskets.

    A trough in the bank/tech relative-strength ratio marks the handover from
    tech leadership to bank leadership; a peak marks the reverse. The interior
    turning point with the larger post-turn move is used, provided it sits at
    least MIN_PHASE_OBS trading days away from both ends; otherwise the sample
    is split in half.
    """
    bank = rets[bank_codes].mean(axis=1)
    tech = rets[tech_codes].mean(axis=1)
    rs = (1.0 + bank).cumprod() / (1.0 + tech).cumprod()  # bank/tech relative strength
    n = len(rs)

    options = []
    for label, date in (("trough", rs.idxmin()), ("peak", rs.idxmax())):
        pos = int(rs.index.get_loc(date))
        if MIN_PHASE_OBS <= pos <= n - MIN_PHASE_OBS:
            post_move = float(rs.iloc[-1] / rs.iloc[pos] - 1.0)
            options.append((abs(post_move), label, date, pos, post_move))
    if options:
        options.sort(key=lambda item: item[0], reverse=True)
        _, label, split, pos, post_move = options[0]
        rule = f"{label} of bank-vs-tech relative strength (day {pos + 1}/{n})"
    else:
        split = rs.index[n // 2]
        post_move = float(rs.iloc[-1] / rs.loc[split] - 1.0)
        rule = (f"midpoint fallback (no relative-strength turning point is at least "
                f"{MIN_PHASE_OBS} trading days from both ends)")
    return split, rs, bank, tech, rule, post_move


def run_panel(panel: pd.DataFrame):
    """PanelOLS with entity effects and entity-clustered standard errors."""
    model = PanelOLS.from_formula("ret ~ 1 + ret_market + EntityEffects", panel)
    result = model.fit(cov_type="clustered", cluster_entity=True)
    return result


def result_row(sector: str, phase: str, start: str, end: str, result, panel: pd.DataFrame):
    return {
        "sector": sector,
        "phase": phase,
        "start": start,
        "end": end,
        "beta": float(result.params["ret_market"]),
        "std_err": float(result.std_errors["ret_market"]),
        "t_stat": float(result.tstats["ret_market"]),
        "p_value": float(result.pvalues["ret_market"]),
        "within_r2": float(result.rsquared_within),
        "n_obs": int(result.nobs),
        "n_entities": int(panel.index.get_level_values(0).nunique()),
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    universe, names, fetched, market = collect_universe()
    all_codes = universe["bank"] + universe["tech"]

    closes = pd.DataFrame({code: fetched[code] for code in all_codes})
    closes["__market__"] = market
    closes = closes.dropna(how="any")

    rets_all = closes.pct_change().dropna()
    rets = rets_all[all_codes]
    mkt = rets_all["__market__"]

    log(f"Sample: {rets.index.min().date()} to {rets.index.max().date()}, "
        f"{len(rets)} trading days, {len(universe['bank'])} banks, "
        f"{len(universe['tech'])} tech stocks")

    split, rs, bank_basket, tech_basket, rule, post_move = detect_split(
        rets, universe["bank"], universe["tech"])
    log(f"Style switch date: {split.date()} ({rule}); post-turn relative move {post_move:+.1%}")
    log(f"Relative strength at split {rs.loc[split]:.3f}; at end {rs.iloc[-1]:.3f}")
    for name, mask in (("Phase 1", rs.index <= split), ("Phase 2", rs.index > split)):
        bank_ret = float((1.0 + bank_basket[mask]).prod() - 1.0)
        tech_ret = float((1.0 + tech_basket[mask]).prod() - 1.0)
        log(f"  {name}: equal-weight banks {bank_ret:+.1%}, tech {tech_ret:+.1%}")

    style = pd.DataFrame({
        "bank_cum_return": (1.0 + bank_basket).cumprod() - 1.0,
        "tech_cum_return": (1.0 + tech_basket).cumprod() - 1.0,
        "relative_strength": rs,
        "phase": np.where(rs.index <= split, "Phase 1", "Phase 2"),
    }, index=rs.index)
    style.index.name = "date"
    style.to_csv(OUTPUT / "style_path.csv", float_format="%.6g")
    log(f"wrote {OUTPUT / 'style_path.csv'}")

    phases = [
        ("Phase 1", rets.index[rets.index <= split], split),
        ("Phase 2", rets.index[rets.index > split], split),
    ]

    rows = []
    for sector, codes in (("Banks", universe["bank"]), ("Tech", universe["tech"])):
        for phase_name, dates, _ in phases:
            sub = rets.loc[dates, codes]
            panel = sub.stack().rename("ret").reset_index()
            panel.columns = ["date", "ticker", "ret"]
            panel["ret_market"] = panel["date"].map(mkt)
            panel = panel.dropna().set_index(["ticker", "date"])
            result = run_panel(panel)
            rows.append(result_row(sector, phase_name,
                                   str(dates.min().date()), str(dates.max().date()),
                                   result, panel))

    table = pd.DataFrame(rows)
    table_path = OUTPUT / "beta_comparison.csv"
    table.to_csv(table_path, index=False, float_format="%.6g")
    log(f"wrote {table_path}")
    print(table.to_string(index=False))

    # ---- chart -----------------------------------------------------------
    labels = [f"{r.sector}\n{r.phase}" for r in table.itertuples()]
    colors = ["#1f4e79" if s == "Banks" else "#c0504d" for s in table["sector"]]
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    x = np.arange(len(table))
    bars = ax.bar(x, table["beta"], yerr=1.96 * table["std_err"], capsize=4,
                  color=colors, alpha=0.9, edgecolor="black", linewidth=0.6)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.0, label="beta = 1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Market beta (coefficient on CSI 300 return)")
    ax.set_title("A-share market beta by sector and market phase")
    lower = table["beta"] - 1.96 * table["std_err"]
    upper = table["beta"] + 1.96 * table["std_err"]
    for bar, value in zip(bars, table["beta"]):
        positive = value >= 0
        # place the label inside the bar next to the zero line so it never
        # collides with the error whisker
        ax.text(bar.get_x() + bar.get_width() / 2, 0.03 if positive else -0.03,
                f"{value:.2f}", ha="center", va="bottom" if positive else "top",
                fontsize=9.5, color="white", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_ylim(min(0.0, float(lower.min())) - 0.15,
                float(upper.max()) + 0.20)
    fig.tight_layout()
    png_path = OUTPUT / "beta_comparison.png"
    fig.savefig(png_path, bbox_inches="tight")
    log(f"wrote {png_path}")

    # ---- quick printed comparison ---------------------------------------
    piv = table.pivot(index="phase", columns="sector", values="beta")
    print()
    print("Beta comparison:")
    print(piv.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
