---
name: "SkinStrategyLab: Data-Driven Recommendation Engine"
tools: [TypeScript, React, Supabase, SQL, AI Vision, GDPR]
image: /assets/img/skinstrategylab-app.png
description: A rules-based skincare recommendation engine with AI photo analysis. A full-stack, GDPR-conscious product on web and mobile, including a B2B embed widget with usage metering.
featured: true
weight: 4
---

# SkinStrategyLab: Data-Driven Recommendation Engine

A deployed product built around a decision engine you can read. SkinStrategyLab scores skin condition across several axes and generates a personalized routine from an explicit priority hierarchy, so every recommendation can be traced back to the rule that produced it.

## The decision engine

Scores across the skin axes (hydration, barrier, sensitivity and others) feed a strict hierarchy: barrier repair first, then intensive hydration, then problem control, then brightening. Aggressive treatments are gated. When the data says the barrier is compromised, they are blocked outright rather than down-weighted. Age, season and environment adjust the output. Every rule is documented and covered by tests, of which there are more than 500.

## AI and data fusion

AI photo analysis on EU-hosted vision models produces axis scores from a selfie. A questionnaire path produces the same scores without a camera. A fusion layer merges the two signals, weights them by capture quality and resolves disagreements through explicit tie-breaker rules. Per-axis confidence is shown to the user rather than hidden, so a low-quality photo reads as a low-confidence result instead of a confident wrong answer.

## Engineering and compliance

The stack is React and TypeScript on the front end with Supabase (PostgreSQL plus edge functions) behind it, shipped to web and to mobile through Capacitor. A B2B embed widget adds brand-level usage metering, rate limiting and row-level security. GDPR was part of the design: EU processing, consent-gated analytics, purge workflows and documented AI-Act records.

## What I took from it

Building a rules engine on noisy input forces you to decide what the system should do when it does not know. That question shaped more of the architecture than the recommendation logic did. Shipping it also meant living with the parts a notebook never has: monitoring, real users, and compliance obligations that do not go away after launch.

> The repository is private (commercial project); a code walkthrough is available on request.
