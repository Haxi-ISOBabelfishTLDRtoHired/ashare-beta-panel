# A-Share Market Beta: Banks vs Technology Across Two Market Phases

A short-horizon, panel fixed-effects study of whether the market beta of Chinese bank
stocks ("old-economy" large caps, sometimes called *laodeng* stocks) differs from that
of A-share technology leaders, and whether that difference moves when the market's
style leadership rotates.

The sample is deliberately narrow: April-December 2026, daily data, 14 stocks, two
phases. It is a case study of one rotation, not a test of a general law.

## Data

- **Source:** Sina daily quotes through `akshare` (the same Sina interface that used to
  be exposed as `stock_zh_a_hist_sina`). In the akshare build used here (1.18.x) that
  function is gone, so the script calls `ak.stock_zh_a_daily` with forward-adjusted
  prices (`adjust="qfq"`) and `ak.stock_zh_index_daily` for the index. East Money
  endpoints (`stock_zh_a_hist_em`) are deliberately not used because they rate-limit.
- **Window:** requested 2026-04-01 to 2026-12-01; first usable return is 2026-04-02,
  last is 2026-12-01 — **163 trading days**.
- **Market index:** CSI 300 (`sh000300`), daily returns.
- **Banks (8):** 601398 ICBC, 601939 CCB, 601288 ABC, 601988 BOC, 600036 CMB,
  601166 Industrial Bank, 600000 SPDB, 002142 Bank of Ningbo.
- **Technology (6):** 002415 Hikvision, 000725 BOE Technology, 603501 Will
  Semiconductor, 002230 iFlytek, 300059 East Money, 688981 SMIC. All six primary tech
  tickers, including the STAR-market 688981, fetched successfully; no fallbacks were
  needed.

## Market phases

The split is data-driven: form equal-weight daily baskets of banks and tech, compute the
bank/tech relative-strength ratio (cumulative bank return / cumulative tech return), and
take its interior turning point. The ratio troughs on **2026-07-09** (trading day 66 of
163), marking the handover from tech leadership to bank leadership; from that trough the
ratio rebounds +51.3% by the end of the sample.

| Phase | Dates | Trading days | What the baskets did |
| --- | --- | --- | --- |
| Phase 1 — tech-led | 2026-04-02 to 2026-07-09 | 66 | banks -3.6%, tech +32.2% |
| Phase 2 — bank-led | 2026-07-10 to 2026-12-01 | 97 | banks +22.1%, tech -19.3% |

Caveat: **the split comes from a rough in-sample read of the style rotation (the trough of
the relative-strength ratio), not from an exact event date.** Moving the break by a few
days would shift the boundary observations between phases; if no interior turning point
existed the script falls back to a plain midpoint split and says so in its log.

## Method

For each of the four sector x phase cells the script estimates

```
ret ~ 1 + ret_market + EntityEffects
```

with `linearmodels.panel.PanelOLS`, entity-clustered standard errors
(`cov_type="clustered", cluster_entity=True`), and a stock-level fixed effect absorbing
time-invariant differences. `ret` is the daily simple return from forward-adjusted closes;
`ret_market` is the same-day CSI 300 return. The coefficient on `ret_market` is the
market beta reported below. The script prints the market beta, clustered standard error,
t-statistic, p-value, within R-squared and the number of observations.

Outputs: `output/beta_comparison.csv`, `output/beta_comparison.png`, plus
`output/style_path.csv` (daily basket returns and the relative-strength path).

## Results: four betas

| Sector | Phase | Beta | Std. err. | t | p-value | Within R² | Obs. | Stocks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banks | Phase 1 | -0.192 | 0.0448 | -4.29 | 2.1e-05 | 0.037 | 528 | 8 |
| Banks | Phase 2 | -0.508 | 0.0349 | -14.54 | <0.001 | 0.190 | 776 | 8 |
| Tech | Phase 1 | 1.232 | 0.1724 | 7.14 | 4.5e-12 | 0.225 | 396 | 6 |
| Tech | Phase 2 | 1.251 | 0.2161 | 5.79 | 1.2e-08 | 0.341 | 582 | 6 |

![Beta comparison](output/beta_comparison.png)

## What the numbers say

1. **Banks had a negative market beta in both phases, and it became more negative in the
   bank-led phase** (-0.19 to -0.51). In this window bank stocks moved *against* the
   CSI 300, consistent with a defensive rotation: when the index fell in Phase 2, banks
   rose. The estimate is not a small-sample fluke in the panel sense (t = -14.5 in
   Phase 2), though the small number of clusters (8) limits how much weight the t-stat
   can carry.
2. **Tech beta was stable and above one** (1.23 in Phase 1, 1.25 in Phase 2): the
   technology basket amplified index moves in both phases, with essentially no shift
   across the rotation.
3. **The bank-tech beta gap widened from 1.42 (Phase 1) to 1.76 (Phase 2).** The
   widening comes almost entirely from banks, not from tech.
4. **Within R² is low for banks** (3.7% and 19.0%) and higher for tech (22.5% and 34.1%),
   which is what negative or near-zero covariance with the index would produce.

## How to run

```bash
pip install -r requirements.txt
python3 analysis.py
```

The script fetches everything from Sina at run time, writes `output/beta_comparison.csv`,
`output/beta_comparison.png` and `output/style_path.csv`, and prints the four regressions
to stdout. No local paths are hardcoded and no Jupyter is needed. Network calls are
throttled and retried; forward-adjusted prices fall back to raw closes if the adjustment
request fails.

## Project structure

```
.
├── analysis.py        # data fetch, phase split, PanelOLS regressions, table and chart
├── requirements.txt   # akshare, pandas, numpy, linearmodels, matplotlib
├── README.md
└── output/
    ├── beta_comparison.csv    # the four sector x phase estimates
    ├── beta_comparison.png    # bar chart of the four betas with 95% CI whiskers
    └── style_path.csv         # daily basket returns and relative-strength path
```

## Limitations

- **Short window, tiny cross-section:** 163 trading days, 8 banks, 6 tech stocks, one
  rotation. Results describe 2026-04 to 2026-12, not A-shares in general.
- **Few clusters:** entity-clustered standard errors with 6-8 clusters are
  downward-biased; p-values should be read as indicative.
- **No controls:** no size, value, momentum or liquidity factors; beta is unconditional on
  anything except the stock fixed effect.
- **Negative beta is a real feature of this sample**, not a sign error: equal-weight
  bank-basket returns correlate -0.4 with the CSI 300 over the full window, and the
  panel estimates sit close to that basket-level regression.
- **Phase split is approximate:** it is the trough of the bank/tech relative-strength
  ratio inside the sample, chosen with a minimum of 40 trading days on each side. It is
  not an announced policy date or an NBER-style turning point.
- **Adjusted prices:** returns use Sina forward-adjusted closes; if the adjustment
  endpoint fails the script falls back to raw closes for that ticker, which would inject
  small dividend gaps into its returns (this did not happen in the final run).
- **Data availability:** Sina's daily history for the STAR-market ticker 688981 worked, so
  the tech basket uses the original six names rather than the 600/002 substitutes.
- **Single market, single currency:** no FX, no cross-listing effects.

## Files

| File | Contents |
| --- | --- |
| `analysis.py` | end-to-end script |
| `requirements.txt` | dependencies |
| `output/beta_comparison.csv` | `sector, phase, start, end, beta, std_err, t_stat, p_value, within_r2, n_obs, n_entities` |
| `output/beta_comparison.png` | bar chart with 95% confidence whiskers |
| `output/style_path.csv` | `date, bank_cum_return, tech_cum_return, relative_strength, phase` |
