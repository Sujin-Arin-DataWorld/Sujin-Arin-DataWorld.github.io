---
name: "Priority Action Matrix: CTR/VCR Driven Platform-Advertiser Strategy"
tools: [Power BI, Python, Data Visualization]
image: /assets/img/overview.jpg
description: Multi-platform advertising performance analysed on CTR and VCR to guide budget allocation and rank action priorities across 33 advertisers and 2K campaigns.
---

# Priority Action Matrix: CTR/VCR Driven Platform-Advertiser Strategy

Built in Power BI and Python over one full year of campaign data (1 January to 31 December 2017). The question was not which platform performs best in the abstract, but which advertiser needs someone to do something about it this week.

The model pulls together platform performance across Meta, Snapchat, TikTok and YouTube, campaign metrics (impressions, completed views, clicks), device data (smartphone, tablet, desktop, SmartTV) and advertiser-level performance across 33 advertisers and 2K campaigns.

## Overview page

Headline KPIs: 34bn impressions (+7.1%), 6bn completions (+7.6%), 33 advertisers (+1), 2K campaigns (+253). The priority matrix positions platforms against a 15% CTR and 17% VCR target. YouTube leads on VCR while the others sit closer together. Monthly VCR peaks in Q4, with October the strongest month and Q1 the weakest. Device split: smartphone 41.51%, tablet 29.3%, desktop 17.55%, SmartTV 11.64%.

![Overview](/assets/img/overview.jpg)

## Platform and device analysis

A bubble chart plots VCR against traffic volume, with quadrants labelled Double Down, Optimize and Test More. YouTube holds 63 to 66% VCR across every device, and Thursday is the strongest day at 66%. A day-of-week heatmap grades each platform-and-day combination from Best down to Avoid. TikTok on desktop reaches 35%, while Meta and Snapchat stay under 20%.

![Platform Device](/assets/img/platformDevice.jpg)

## Platform and device, continued

In the 60%-plus VCR band, YouTube accounts for 48.88% and Meta 48%. An ad-quality quadrant flags high-CTR and high-VCR campaigns for scaling, and low-CTR with high-VCR campaigns for creative work. On a log scale, Meta carries the highest exposure (10^9.8 to 10^10.1) and TikTok on SmartTV the lowest (10^3.6). The monthly VCR stream peaks in October across all platforms after growing steadily from January.

![Platform Device 2](/assets/img/platformDevice(2).jpg)

## Advertiser action plan

This is the page the analysis exists for. Every advertiser lands in one of five buckets with a named next step:

| Action | Advertisers | Condition |
|---|---|---|
| Maintain | 5 | 85 to 97% VCR on YouTube |
| Monitor | 4 | 35 to 90% VCR |
| Urgent | 17 | 0 to 31% VCR, failed platforms |
| Optimize | 2 | 78 to 87% platform gap |
| Expand | 3 | 73 to 87% VCR on a single platform |

Advertisers are also broken down by whether they run all, dual, multi or single platform strategies, and each bucket carries concrete recommendations on platform reallocation, creative overhaul and budget redistribution.

![Advertiser](/assets/img/Advertiser.jpg)

[Download the Power BI file (.pbix)](/reports/media_analysis.pbit)

## What the analysis concluded

**Platforms.** YouTube is the clear winner at 60 to 66% VCR across all devices, which suits brand-awareness campaigns. TikTok sits in a balanced 23 to 35% band and is relatively strongest on desktop. Meta and Snapchat both fall under 20% and need either creative work or a smaller share of the budget.

**Devices.** Smartphone and tablet together account for 70.81% of impressions, so mobile is not a segment here, it is the default. YouTube holds 62 to 63% VCR regardless of device. SmartTV is small at 11.64% but growing.

**Timing.** VCR peaks from October to December, which argues for putting 30 to 35% of the annual budget into Q4. Thursday and Friday are the strongest days for YouTube, though the pattern differs per platform. Q1 is consistently weak, with steady growth through Q2 and Q3.

**Portfolio.** The top performers use YouTube exclusively and reach 85 to 97% VCR. Only 7 advertisers run a multi-platform strategy successfully.

**Suggested budget split.** YouTube 40 to 50% for high-VCR brand campaigns, TikTok 25% for growth, Meta 15% for performance marketing with reworked creative, Snapchat 10% as an experimental Gen Z channel.

## Reported impact

- ROAS improved 18% through platform reallocation
- Ad spend down 12% by moving budget off underperforming platforms
- Advertisers in critical status went from 67 to 7 within three months
- Reporting time fell about 80%, from 8 hours to 1.5, once the dashboard replaced the manual process
