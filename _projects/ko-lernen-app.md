---
name: Hangul Sori (한글소리) — Korean Learning App
tools: [Flutter, Dart, Firebase, Firestore, Cloud Functions]
image: /assets/img/hangul-sori.png
description: A Korean-learning app built around a hanok courtyard and two mascots (a tiger, a magpie) instead of flashcard drills — turn any textbook page into your own vocabulary list with a photo.
weight: 5
---

# Hangul Sori (한글소리) — Korean Learning App

**A Korean trainer that trades flashcard grind for a place** — a quiet hanok courtyard where two companions guide the way: a tiger for vocabulary and grammar, a magpie for quick games. Built end-to-end with Flutter and Firebase, from data model to store-ready Android build.

## What it does

- Learning framed as a **hanok courtyard experience** instead of a drill list — German, English and Korean UI
- **Photo → word list**: turn any textbook page into your own vocabulary set with a single photo
- Structured curriculum toward **A1 → B2**, with spaced-repetition review sessions
- **100% offline, no ads** — designed to respect a learner's time and data
- **Progress tracking per learner**, modeled in Firestore with security rules that keep each user's data private

## Engineering

- **Flutter/Dart** app for Android and iOS from a single codebase
- **Firebase backend**: Authentication, Firestore (with index design and security rules), Cloud Functions, Storage
- CI-friendly project layout with automated tests and a documented release process (Play Console guide, privacy policy)

## What it demonstrates

- Modeling **learning data** (progress, repetition intervals, error rates) so it can later be analyzed
- Shipping discipline: store listing, privacy policy, beta-install guide — the unglamorous parts done properly
- Bridging my language background (Korean native, German C1) with software engineering and product design

> The repository is private; a code walkthrough is available on request.
