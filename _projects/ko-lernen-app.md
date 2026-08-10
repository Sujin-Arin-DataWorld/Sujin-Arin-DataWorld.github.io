---
name: "Hangul Sori (한글소리): Korean Learning App"
tools: [Flutter, Dart, Firebase, Firestore, Cloud Functions]
image: /assets/img/hangul-sori.png
description: A Korean-learning app built around a hanok courtyard and two mascots, a tiger and a magpie, instead of flashcard drills. Turn any textbook page into your own vocabulary list with a photo.
weight: 5
---

# Hangul Sori (한글소리): Korean Learning App

A Korean trainer that gives you a place instead of a drill list. The app is set in a quiet hanok courtyard with two companions: a tiger for vocabulary and grammar, a magpie for quick games. Built end to end with Flutter and Firebase, from the data model to a store-ready Android build.

## What it does

- Learning is framed as a hanok courtyard rather than a deck of cards, with a German, English and Korean interface
- **Photo to word list**: point the camera at a textbook page and it becomes your own vocabulary set
- A structured curriculum from A1 to B2, with spaced-repetition review sessions
- Fully offline and ad-free
- Per-learner progress modeled in Firestore, with security rules that keep each user's data private

## Engineering

Flutter and Dart give Android and iOS from one codebase. Firebase handles the rest: Authentication, Firestore with its own index design and security rules, Cloud Functions and Storage. The project layout is CI-friendly, with automated tests and a documented release process covering the Play Console listing and the privacy policy.

## What I took from it

The part that carried over into my analytics work was modelling the learning data itself: progress, repetition intervals and error rates all had to be stored in a shape that could be analysed later, not just displayed. The rest of the lesson was shipping discipline. Store listing, privacy policy and beta-install guide are the unglamorous half, and skipping any of them means the app never reaches anyone.

> The repository is private; a code walkthrough is available on request.
