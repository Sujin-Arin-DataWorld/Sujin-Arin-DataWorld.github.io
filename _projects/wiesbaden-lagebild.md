---
name: "Wiesbaden-Lagebild: Open-Data Citizen Dashboard"
tools: [Open Data, Data Visualization, JavaScript, Leaflet, Chart.js, Python ETL]
image: /assets/img/wiesbaden-lagebild.png
description: A multilingual citizen dashboard for the City of Wiesbaden. Official open data on housing, elections, childcare and mobility, with all 26 Ortsbezirke on interactive maps.
featured: true
weight: 2
---

# Wiesbaden-Lagebild: Open-Data Citizen Dashboard

A self-contained, multilingual dashboard that makes the official open data of the state capital Wiesbaden explorable without downloading anything.

- **6 views**: Home, Everyday Life, Housing, Democracy, Participation, Data
- **5 languages**: German, English, Turkish, Ukrainian, Korean
- **26 city districts** (Ortsbezirke) on interactive Leaflet maps, covering election turnout 2026 against 2021, rents, land values, EV charging and childcare coverage
- **4 citizen-participation features**, including a defect reporter (Mängelmelder) and a "data wish" vote that emails the three most requested datasets to the city's open-data team

## ▶ Live Demo

<div class="embed-responsive" style="border: 1px solid rgba(0,0,0,0.1); border-radius: 8px; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.1);">
  <iframe src="/assets/wiesbaden-lagebild/index.html" height="820" width="100%" frameborder="0" title="Wiesbaden-Lagebild Dashboard"></iframe>
</div>

{% include elements/button.html link="/assets/wiesbaden-lagebild/index.html" text="Open Dashboard Full-Screen" %}
{% include elements/button.html link="/assets/wiesbaden-explorer.html" text="Bonus: Live Open-Data Catalog Explorer (239 datasets)" %}

## Why I built it

Wiesbaden's open-data portal publishes 254 datasets, but an anonymous visitor gets no preview, no chart and no map. To find out what is inside a dataset you have to download a CSV and open Excel. I wanted to see what the same data looks like when it is prepared for people rather than for file formats.

## Data Sources

| Source | Datasets | License |
|---|---|---|
| opendata.cloud.wiesbaden.de | Mietspiegel 2025, asking rents 2007 to 2024, land values 2000 to 2024, election turnout 2026 and 2021, EV charging points, childcare coverage | CC BY 4.0 |
| OpenStreetMap | 26 district boundaries plus city boundary, fuel stations, charging points | ODbL |

## How it works

Python ETL scripts fetch, clean and validate each dataset. That means fixing encodings, parsing German number formats, and normalizing district names against a reference list, because the administrative spellings drift between years. The scripts emit compact JS data modules, and a build script inlines every library and dataset into a single HTML file. No backend, no tracking, and it works offline.

Leaflet and Chart.js handle the maps and charts, with a small i18n layer driving the five languages. Charts have table alternatives, navigation works from the keyboard, and text meets high-contrast requirements.

## What I took from it

Most of the effort went into the messy parts: statistical district codes that do not match their published names, formats that change from one year to the next, and licence terms that decide what you are allowed to show. The visualization was the easy half. Working in a public-sector context also meant treating privacy and BITV accessibility as constraints from the start rather than as a final checklist.

*Companion deliverables: a formal improvement proposal for the city's open-data portal (inline dataset explorer, modeled on Singapore's data.gov.sg) and a citizen-science micro-climate pilot concept ("Hitzeinsel Wiesbaden", modeled on CurieuzeNeuzen Flanders).*
