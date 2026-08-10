---
name: "beingSmart: Automated Data Pipeline with AI Reporting"
tools: [Python, pandas, ETL, GitHub Actions, APIs, Claude API]
image: /assets/img/beingsmart.svg
description: An end-to-end market-data pipeline that ingests data, computes indicators, classifies market regimes and publishes an AI-assisted daily report. It runs itself on GitHub Actions.
featured: true
weight: 3
---

# beingSmart: Automated Data Pipeline with AI Reporting

A daily data pipeline that runs itself. Every business day, with no manual step, the system:

1. **Ingests** daily price data for a watch-universe of ETFs and large caps (yfinance, with an Alpaca fallback for missing data)
2. Captures a **macro snapshot**: VIX, DXY, yields, gold, oil, major indices
3. **Computes indicators**: SMA, RSI, MACD, ATR, volume ratios
4. **Classifies the market regime** (BULL / CHOPPY / BEAR / RISK_OFF) from VIX, trend and breadth
5. Applies **rule-based screening** and scores signals from 0 to 100 across six weighted factors
6. Runs **data-quality guards**. If source data is incomplete, the report is flagged DEGRADED and risky outputs are blocked
7. Generates an **AI-assisted interpretation** (Claude API) on top of the rule-based results
8. **Publishes a Markdown report and commits it to GitHub**, all from a scheduled GitHub Actions workflow

## Architecture

```
yfinance / Alpaca / FRED  →  ingest  →  indicators  →  regime
        →  screening & scoring  →  risk checks (sizing, correlation, drawdown guard)
        →  AI interpretation  →  Markdown report  →  auto-commit (GitHub Actions, cron)
```

Every strategy parameter lives in `config.yaml`, so there is one place to change behaviour and one place to audit it. A backtesting engine runs walk-forward analysis on rolling out-of-sample windows to catch over-fitting, alongside a parameter grid search. A paper-trading simulation tracks the same rules against a benchmark without touching real money. Network calls retry, failures surface as explicit states, and runs are reproducible.

## What I took from it

The interesting part was not the indicators. It was everything around them: what happens when a source returns half a day of data, how you notice that before the report goes out, and how you stop a backtest from flattering itself. The README says plainly what the backtest does not cover, which turned out to be more useful than a better-looking equity curve.

> Personal research project, not investment advice. The repository is private; a code walkthrough is available on request.
