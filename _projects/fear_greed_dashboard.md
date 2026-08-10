---
name: Fear & Greed Market Analysis Dashboard
tools: [Python, Plotly, Data Analysis]
image: /assets/img/fear_greed_preview.png
description: An interactive dashboard on how market sentiment, measured by the Fear & Greed Index, lines up with stock performance across sectors.
category: finance
weight: 6
---

# Fear & Greed Market Analysis Dashboard

This project looks at how the Fear & Greed Index lines up with stock market performance. It covers January 2023 to March 2025 and shows which stocks hold up during fear phases and which ones give the gains back after greed phases.

<div class="embed-responsive">
  <iframe src="/assets/fear_greed_dashboard.html" height="800px" width="100%" frameborder="0" style="border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);"></iframe>
</div>

{% include elements/button.html link="/assets/fear_greed_dashboard.html" text="Explore Interactive Dashboard" %}

## What the dashboard does

It isolates the stocks that perform during fear periods (index at or below 25) and the ones that decline after greed periods (index at or above 75), adds volume analysis per stock group, and lets you filter by sector group.

## Stocks and sectors analysed

| Ticker | Company/ETF | Sector Group |
|--------|-------------|--------------|
| TSLA | Tesla | Technology |
| NVDA | NVIDIA | Technology |
| JPM | JPMorgan Chase | Financials |
| SPY | S&P 500 ETF | Financials |
| XOM | Exxon Mobil | Commodities |
| X | US Steel | Commodities |
| ALB | Albemarle | Commodities |
| WMT | Walmart | Consumer Staples |
| CAT | Caterpillar | Industrials |
| GLD | Gold ETF | Safe-Haven |

Grouping by sector is what makes the comparison readable. Individual tickers move for their own reasons, but the sector level is where a sentiment pattern either appears or does not.

## What the data showed

Technology stocks returned roughly 15% more during extreme fear periods. Gold (GLD) did its job and outperformed during greed periods. Consumer staples were the steadiest holding regardless of sentiment, and trading volume rose across every sector at both sentiment extremes.

One caveat worth stating: this is a two-year window on ten tickers. The patterns are suggestive, not established.
