---
name: Superstore Sales Dashboard (Power BI)
tools: [Power BI, DAX, Data Visualization]
image: /assets/img/sales-overview.jpg
description: Interactive Power BI sales dashboard covering revenue, profit and product performance, including a page dedicated to loss-making SKUs.
featured: false
weight: 6
---

# Superstore Sales Dashboard (Power BI)

A four-page Power BI report over the Superstore dataset, built to answer where the money comes from and, more usefully, where it leaks out. The data model joins orders (date, amount, profit, quantity), products (category and sub-category) and customers (segment and region).

## Overview

Total sales, profit, margin and order count, with the monthly trend against the previous month and a breakdown by category, segment, region and state.

![Overview](/assets/img/sales-overview.jpg)

## Category analysis

Profit by category and sub-category, a profit-percentage against sales scatter plot, the profit-percentage trend over time, and customer count and average order value per sub-category.

![Category](/assets/img/sales-category.jpg)

## Loss-making products

The page I find most useful. It ranks the ten worst products by loss, shows how those losses distribute across categories, tracks them by month, and breaks them down by quantity so you can tell a slow bleed from a single bad order.

![Loss-Making](/assets/img/sales-loss.jpg)

## Profitable products

Top earners, their contribution to overall profit, sub-category trends and category-level profitability.

![Profitable](/assets/img/sales-profitable.jpg)

## What the report shows

Sales concentrate in a small number of categories, which is the usual Pareto shape. Office Supplies and Technology carry the profit, while parts of the Furniture range lose money order after order. Splitting profitable and unprofitable SKUs onto their own pages makes that split obvious at a glance, which a single combined view never managed.

[Download the Power BI file (.pbix)](/reports/salesReport_PowerBI.pbix)
