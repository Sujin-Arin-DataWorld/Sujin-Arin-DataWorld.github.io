---
name: Financial News Sentiment Analysis
tools: [Python, NLP, FinBERT, AlphaVantage, GDELTDoc, Data Visualization]
image: /assets/img/financial-sentiment-analysis.png
description: Sentiment analysis of 9,235 financial and economic news articles collected from January 2023 to December 2024. My IHK final project.
---

# Financial News Sentiment Analysis

My IHK final project. I collected 9,235 news articles published between January 2023 and December 2024, classified their sentiment with FinBERT, and shipped the result as a dashboard and an open dataset.

## Collecting the articles

The articles came from the AlphaVantage API and GDELTDoc, searched across ten keyword groups:

Trump_Trade_Policy, Russia_Ukraine_Conflict, Monetary_Policy, Market_Indicators, Economic_Indicators, Financial_Markets, Tech_Sector, Global_Trade, Energy_Oil, Stock_Market.

Each group held its own set of search terms. Collection ran as daily API calls with rate limiting so the sources would not throttle me, and every batch went through deduplication and content validation before it was kept.

Cleaning took more effort than collecting. I stripped HTML and special characters, dropped duplicates by title and content similarity, removed anything under 100 words, ran language detection to keep the set English-only, and extracted publication date, source and category so the data could be segmented later.

## Classifying sentiment

I used FinBERT, a BERT model fine-tuned on financial text. General-purpose sentiment models read financial language badly, both because the neutral register of financial reporting confuses them and because the vocabulary carries meanings they were never trained on.

The final distribution across 9,235 articles:

| Sentiment | Share | Articles |
|---|---|---|
| Neutral | 45.8% | 4,230 |
| Positive | 32.7% | 3,020 |
| Negative | 21.5% | 1,985 |

## Modelling

I then tested whether sentiment carried any signal about market movement. RandomForest and GradientBoosting classifiers ran over temporal features combined with sentiment indicators and economic data, with Optuna searching the parameter space and cross-validation checking that the results generalized.

The models found relationships worth noting but nothing I would call predictive. That is the honest summary, and it is the part of the project I would want to discuss.

## What the data showed

Tech-sector coverage was the most positive overall, concentrated around AI and semiconductor news. Russia-Ukraine coverage ran negative throughout, with short positive spells during ceasefire discussions. Monetary-policy sentiment moved in cycles that tracked Federal Reserve announcements.

Two temporal patterns stood out. Sentiment shifts lagged behind the events that caused them, and weekend coverage was more extreme in both directions than weekday coverage. Volatility also rose during earnings seasons.

Source type mattered as well: specialist financial outlets produced more consistent classifications than general news outlets writing about the same topic.

## Dashboard and dataset

- **[Interactive dashboard](https://sujin-arin-dataworldappio-4zijytn9sndcbia7s69mab.streamlit.app/)**: sentiment trends over time, keyword frequency, sector comparisons and filtering, built in Streamlit.
- **[Full dataset (CSV)](/assets/data/financial_news_sentiment.csv)**: all 9,235 classified articles, free to download and re-analyse.

## Where it goes next

The obvious next step is joining the sentiment series to stock price data to test whether the correlation holds up under proper time-series analysis. That is the version of this project I actually want to build, and the current models are not good enough for it yet.

## Tech stack

Python with pandas for the analysis, AlphaVantage and GDELTDoc for the data, FinBERT for classification, Optuna for hyperparameter search, Matplotlib, Seaborn and Plotly for the charts, Jupyter for the working notebooks, and Streamlit for the dashboard.
