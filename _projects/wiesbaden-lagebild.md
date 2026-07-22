---
name: Wiesbaden-Lagebild — Open-Data Citizen Dashboard
tools: [Open Data, Data Visualization, JavaScript, Leaflet, Chart.js, Python ETL]
image: /assets/img/wiesbaden-lagebild.svg
description: A multilingual citizen dashboard for the City of Wiesbaden — official open data on housing, elections, childcare and mobility, with interactive maps across 26 districts.
featured: true
weight: 2
---

# Wiesbaden-Lagebild — Open-Data Citizen Dashboard

**A self-contained, multilingual dashboard that turns the official open data of the State capital Wiesbaden into something citizens can actually explore.**

- **6 views**: Home · Everyday Life · Housing · Democracy · Participation · Data
- **5 languages**: German, English, Turkish, Ukrainian, Korean
- **26 city districts** (Ortsbezirke) on interactive Leaflet maps — election turnout 2026 vs 2021, rents, land values, EV charging, childcare coverage
- **4 citizen-participation features**, incl. a defect reporter (Mängelmelder) and a "data wish" vote that emails the top-3 requested datasets to the city's open-data team

## ▶ Live Demo

<div class="embed-responsive" style="border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.1);">
  <iframe src="/assets/wiesbaden-lagebild/index.html" height="820" width="100%" frameborder="0" title="Wiesbaden-Lagebild Dashboard"></iframe>
</div>

{% include elements/button.html link="/assets/wiesbaden-lagebild/index.html" text="Open Dashboard Full-Screen" %}
{% include elements/button.html link="/assets/wiesbaden-explorer.html" text="Bonus: Live Open-Data Catalog Explorer (239 datasets)" %}

## Why I built it

Wiesbaden's open-data portal publishes 254 datasets — but for anonymous visitors there is **no preview, no chart, no map**. Anyone who wants to know what's inside a dataset has to download a CSV and open Excel. I wanted to show what the same data can do when it's prepared for people instead of file formats.

## Data Sources

| Source | Datasets | License |
|---|---|---|
| opendata.cloud.wiesbaden.de | Mietspiegel 2025, asking rents 2007–2024, land values 2000–2024, election turnout 2026/2021, EV charging points, childcare coverage | CC BY 4.0 |
| OpenStreetMap | 26 district boundaries + city boundary, fuel stations, charging points | ODbL |

## How it works

- **Python ETL scripts** fetch, clean and validate each dataset (encoding fixes, German number formats, district-name normalization against a reference list) and emit compact JS data modules.
- A **build script** inlines all libraries and data into one self-contained HTML file — no backend, no tracking, works offline.
- **Leaflet + Chart.js** render the maps and charts; a small i18n layer drives the 5 languages.
- Accessibility: table alternatives for charts, keyboard navigation, high-contrast text.

## What it demonstrates

- End-to-end ownership: raw open data → ETL → data model → visualization → citizen-facing product
- Working with **real, messy administrative data** (statistical district codes, changing formats across years)
- Public-sector context: data licenses, privacy (no personal data, no tracking), accessibility (BITV-aware)

*Companion deliverables: a formal improvement proposal for the city's open-data portal (inline dataset explorer, modeled on Singapore's data.gov.sg) and a citizen-science micro-climate pilot concept ("Hitzeinsel Wiesbaden", modeled on CurieuzeNeuzen Flanders).*
