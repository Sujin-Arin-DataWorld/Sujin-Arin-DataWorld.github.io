---
name: ko_lernen — Korean Learning App (A1→B2)
tools: [Flutter, Dart, Firebase, Firestore, Cloud Functions]
image: /assets/img/ko-lernen.svg
description: A personal Korean-language trainer for German speakers (A1→B2), built with Flutter and Firebase — spaced-repetition learning data modeled in Firestore.
weight: 5
---

# ko_lernen — Korean Learning App (A1→B2)

**A mobile Korean trainer for German speakers**, built end-to-end with Flutter and Firebase — from data model to store-ready Android build.

## What it does

- Structured curriculum from **A1 to B2**, organized as lessons, vocabulary decks and review sessions
- **Progress tracking per learner** — learning data is modeled in Firestore with security rules that keep each user's data private
- Localized UI (German ↔ Korean), audio support and offline-friendly assets

## Engineering

- **Flutter/Dart** app for Android and iOS from a single codebase
- **Firebase backend**: Authentication, Firestore (with index design and security rules), Cloud Functions, Storage
- CI-friendly project layout with automated tests and a documented release process (Play Console guide, privacy policy)

## What it demonstrates

- Modeling **learning data** (progress, repetition intervals, error rates) so it can later be analyzed
- Shipping discipline: store listing, privacy policy, beta-install guide — the unglamorous parts done properly
- Bridging my language background (Korean native, German C1) with software engineering

> The repository is private; a code walkthrough is available on request.
