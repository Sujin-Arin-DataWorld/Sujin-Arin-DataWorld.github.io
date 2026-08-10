---
name: Sales Data Analysis (SQL)
tools: [SQL, Database]
image: /assets/img/sql-project-thumbnail.png
description: Sales data analysis in SQL alone, building consolidated customer and product reports as views.
---

# Sales Data Analysis (SQL Only)

Built on SQL Server (Azure SQL), with no BI tool and no Python in the pipeline. The goal was to see how far consolidated reporting gets using views alone, so that anything downstream can read a single clean table instead of re-deriving the same metrics.

## Data

Three tables in a gold layer:

- `gold.fact_sales`: orders, sales_amount, quantity, order_date and the join keys
- `gold.dim_customers`: customer attributes
- `gold.dim_products`: product attributes, category, cost

## Customer report (view)

The view `gold.report_customers` consolidates total_orders, total_sales, total_quantity, recency in months since the last order, lifespan, average order value, average monthly spending, age_group, and a customer_segment of VIP, Regular or New.

Full SQL: [12.Report_Customer.sql](/sql/12.Report_Customer.sql)

```sql
-- excerpt
CREATE VIEW gold.report_customers AS
WITH base_query AS (
  SELECT f.order_number, f.product_key, f.order_date, f.sales_amount, f.quantity,
         c.customer_key, c.customer_number,
         CONCAT(c.first_name, ' ', c.last_name) AS customer_name,
         DATEDIFF(year, c.birthdate, GETDATE()) AS age
  FROM gold.fact_sales f
  LEFT JOIN gold.dim_customers c ON c.customer_key = f.customer_key
  WHERE f.order_date IS NOT NULL
),
customer_aggregation AS (
  SELECT customer_key, customer_number, customer_name, age,
         COUNT(DISTINCT order_number) AS total_orders,
         SUM(sales_amount) AS total_sales,
         SUM(quantity) AS total_quantity,
         COUNT(DISTINCT product_key) AS total_product,
         MAX(order_date) AS last_order_date,
         DATEDIFF(month, MIN(order_date), MAX(order_date)) AS lifespan
  FROM base_query
  GROUP BY customer_key, customer_number, customer_name, age
)
SELECT ..., -- (see full SQL)
       CASE WHEN total_orders=0 THEN 0 ELSE total_sales/total_orders END AS AOV,
       CASE WHEN lifespan=0 THEN total_sales ELSE total_sales/lifespan END AS avg_monthly_spending
FROM customer_aggregation;
```

The two CASE guards matter more than they look. A customer with zero orders and a customer whose first and last order fall in the same month both divide by zero otherwise, and both are common in real data.
