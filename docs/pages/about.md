---
layout: page
title: About Me
permalink: /about/
weight: 1
---

## About Me

<div class="row justify-content-between">
  <div class="col-md-8">
    <p>Hi, I am <strong>{{ site.author.name }}</strong> 👋</p>
    <p>I am a <strong>data analyst</strong> based in Frankfurt am Main, focused on <strong>public-sector &amp; open data, Business Intelligence, and data pipelines</strong>. My mission is to turn complex data into clear, trustworthy insights that support better decisions — for administrations, teams, and citizens.</p>
    <p>I am a <strong>career changer (Quereinsteigerin)</strong>: after a university degree (recognized in Germany), I completed a one-year, IHK-certified data-analytics <em>Weiterbildung</em> at Data Smart GmbH and have been building end-to-end data projects ever since. I work in <strong>Power BI, SQL, Python and Excel</strong>, and I speak <strong>Korean (native), German (C1), English and Chinese</strong>.</p>
    <p>I am open to roles in the <strong>Rhein-Main region</strong> — Frankfurt, Wiesbaden, Mainz, Gießen — including the public sector (öffentlicher Dienst).</p>
  </div>
  <div class="col-md-4 mt-md-0 mt-4">
    <img src="{{ site.author.image }}" alt="{{ site.author.name }}" class="img-fluid rounded-circle">
  </div>
</div>

<div class="row mt-4 mb-5">
  <div class="col-md-12 text-center">
    <a class="btn btn-success btn-lg" href="/assets/pdf/SujinPark_CV(EN_DE).pdf" target="_blank">
      <i class="fas fa-file-download"></i> Download My CV
    </a>
  </div>
</div>

## Focus Areas

<div class="row">
  <div class="col-md-6">
    <div class="card mb-3">
      <div class="card-body">
        <h5>🏛️ Public Sector &amp; Open Data</h5>
        <p>Turning official open data into accessible dashboards and analyses — statistics, elections, housing, mobility.</p>
      </div>
    </div>
  </div>
  <div class="col-md-6">
    <div class="card mb-3">
      <div class="card-body">
        <h5>📊 Business Intelligence (Power BI)</h5>
        <p>Data models, DAX measures, and interactive dashboards that make KPIs and trends easy to read and act on.</p>
      </div>
    </div>
  </div>
  <div class="col-md-6">
    <div class="card mb-3">
      <div class="card-body">
        <h5>🔄 Data Pipelines &amp; Automation</h5>
        <p>Ingesting, cleaning, and validating data from multiple sources, then automating recurring reports end-to-end.</p>
      </div>
    </div>
  </div>
  <div class="col-md-6">
    <div class="card mb-3">
      <div class="card-body">
        <h5>📈 Data Visualization</h5>
        <p>Clear, accessible visuals — from Power BI reports to interactive maps — that communicate findings to any audience.</p>
      </div>
    </div>
  </div>
</div>

## What I'm Building

<div class="alert alert-info" role="alert">
  <p>My recent work spans exactly the areas I want to grow in:</p>
  <ul>
    <li><strong>Wiesbaden-Lagebild</strong> — a multilingual open-data citizen dashboard for the City of Wiesbaden, combining official statistics, election data, housing figures and interactive maps.</li>
    <li><strong>beingSmart</strong> — an automated daily data pipeline (ingest → indicators → reporting) that runs itself via GitHub Actions and adds an AI-assisted summary.</li>
    <li><strong>SkinStrategyLab</strong> — a full-stack, data-driven recommendation engine deployed as a real web/mobile product.</li>
  </ul>
  <p>See the <a href="../projects/" class="alert-link">Projects page</a> for details and live demos.</p>
</div>

## Skills

{% include about/skills.html title="Technical Skills" source=site.data.programming-skills %}

{% include about/skills.html title="Analytics & BI" source=site.data.other-skills %}

## Experience & Education

{% include about/timeline.html %}

## Let's Connect!

<div class="row">
  <div class="col-md-8">
    <p>I'm always open to discussing data-analyst roles, open-data projects, or opportunities to collaborate — especially in the Rhein-Main region and the public sector.</p>
    <p>Feel free to reach out via email or connect with me on LinkedIn and GitHub.</p>
    <p>
      <a class="btn btn-primary" href="mailto:sujin.arin.park@gmail.com">
        <i class="fas fa-envelope"></i> Email Me
      </a>
      <a class="btn btn-dark" href="https://github.com/Sujin-Arin-DataWorld">
        <i class="fab fa-github"></i> GitHub
      </a>
      {% if site.author.linkedin %}
      <a class="btn btn-info" href="https://www.linkedin.com/in/sujin-arin-park/">
        <i class="fab fa-linkedin"></i> LinkedIn
      </a>
      {% endif %}
    </p>
  </div>
</div>
