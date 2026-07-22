---
name: SkinStrategyLab — Data-Driven Recommendation Engine
tools: [TypeScript, React, Supabase, SQL, AI Vision, GDPR]
image: /assets/img/skinstrategylab-app.png
description: A rules-based skincare recommendation engine with AI photo analysis — a full-stack, GDPR-conscious product deployed on web and mobile, including a B2B embed widget with usage metering.
featured: true
weight: 4
---

# SkinStrategyLab — Data-Driven Recommendation Engine

**A real, deployed product built around a transparent decision engine.** SkinStrategyLab analyzes skin-condition scores across multiple axes and generates personalized routines — with an explicit, auditable priority hierarchy instead of a black box.

## The decision engine

- Scores across multiple skin axes (hydration, barrier, sensitivity, …) feed a **strict rule hierarchy**: barrier repair → intensive hydration → problem control → brightening
- **Safety gating**: aggressive treatments are blocked when the data says the skin barrier is compromised
- Age, seasonal and environmental context adjust the output; every rule is documented and testable (500+ automated tests)

## AI + data fusion

- **AI photo analysis** (EU-hosted vision models) produces axis scores from a selfie
- A **questionnaire path** produces the same scores without a camera
- A **fusion layer** merges both signals, weights them by capture quality, and resolves conflicts with explicit tie-breaker rules — including per-axis confidence levels shown to the user

## Engineering & compliance

- Full-stack: React/TypeScript frontend, Supabase (PostgreSQL + edge functions) backend, deployed on web and as a mobile app (Capacitor)
- **B2B embed widget** with brand-level usage metering, rate limiting and row-level security
- **GDPR-conscious by design**: EU processing, consent-gated analytics, purge workflows, documented AI-Act records

## What it demonstrates

- Designing a **transparent, rules-based decision system** on top of noisy input data — and validating it with tests
- SQL data modeling with real multi-tenancy and security requirements
- Shipping: not a notebook, but a product with users, monitoring and compliance duties

> The repository is private (commercial project); a code walkthrough is available on request.
