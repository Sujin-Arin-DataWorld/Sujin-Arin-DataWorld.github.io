---
name: beingSmart — Automated Data Pipeline with AI Reporting
tools: [Python, pandas, ETL, GitHub Actions, APIs, Claude API]
image: /assets/img/beingsmart.svg
description: An end-to-end market-data pipeline that ingests, computes indicators, classifies market regimes and publishes an AI-assisted daily report — fully automated via GitHub Actions.
featured: true
weight: 3
---

# beingSmart — Automated Data Pipeline with AI Reporting

**A daily data pipeline that runs itself.** Every business day, without any manual step, the system:

1. **Ingests** daily price data for a watch-universe of ETFs and large caps (yfinance, with an Alpaca fallback for missing data)
2. Captures a **macro snapshot** — VIX, DXY, yields, gold, oil, major indices
3. **Computes indicators** — SMA, RSI, MACD, ATR, volume ratios
4. **Classifies the market regime** (BULL / CHOPPY / BEAR / RISK_OFF) from VIX, trend and breadth
5. Applies **rule-based screening** and scores signals 0–100 (6 weighted factors)
6. Runs **data-quality guards** — if source data is incomplete, the report is flagged DEGRADED and risky outputs are blocked
7. Generates an **AI-assisted interpretation** (Claude API) on top of the rule-based results
8. **Publishes a Markdown report and commits it to GitHub — all via a scheduled GitHub Actions workflow**

## Architecture

```
yfinance / Alpaca / FRED  →  ingest  →  indicators  →  regime
        →  screening & scoring  →  risk checks (sizing, correlation, drawdown guard)
        →  AI interpretation  →  Markdown report  →  auto-commit (GitHub Actions, cron)
```

- **Config as single source of truth** — all strategy parameters live in `config.yaml`
- **Backtesting engine** with walk-forward analysis (rolling out-of-sample) to detect over-fitting, plus a parameter grid search
- **Paper-trading simulation** tracks the rules against a benchmark without touching real money
- Robust operations: retries on network calls, explicit failure states, reproducible runs

## What it demonstrates

- **Data engineering in practice**: multi-source ingestion, validation, transformation, automated delivery
- **Automation end-to-end**: no human in the loop from raw data to published report
- **Honest analytics**: data-quality gates, over-fit detection, and clearly documented limitations — the README states explicitly what the backtest does *not* cover

> ⚠️ Personal research project — not investment advice. The repository is private; a code walkthrough is available on request.
