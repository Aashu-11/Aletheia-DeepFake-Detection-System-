# Product

<!-- impeccable:product-schema 1 -->

Facts below come from the project's vision document and the challenge form. Items marked (assumed) were inferred and not confirmed by the team.

## Platform

web

## Stack

Delegated: Vite, React, TypeScript, Tailwind and shadcn/ui, served as static files by the FastAPI backend so the whole product runs on one machine without internet.

## Users

Police officers who receive files from a complainant, forensic examiners who review what the checks found, and supervisors who release the report. They work at a desk in a lit office (assumed), often for hours, in Arabic or English.

## Product Purpose

Aletheia is a case workspace for suspected fake media. An officer uploads audio, video, images and messages. Independent checks run on each file. The examiner sees which part of which file led to each result, records a decision, and a supervisor releases a report. Success is an examiner who can defend every sentence in that report.

## Positioning

Every statement opens the exact second, frame, face or line it came from, and nothing hides a check that failed, did not apply or could not decide. There is no overall score for a case.

## Operating Context

Runs on the agency's own machine. Originals are hashed and kept read-only. Every action enters a hash-chained record. Entered in the Detection & Analysis track of the Dubai Police DeepfakeX Challenge.

## Capabilities and Constraints

- Results: signals found, no signals found, inconclusive, information only. "No signals found" never means genuine.
- Run states: waiting, running, completed, not applicable, not supported, failed, cancelled.
- Roles: officer, examiner, supervisor, administrator, plus membership per case.
- The assistant explains and organises. It never decides.
- A report cannot be released while a signal is unreviewed or a failed check has no written reason.
- Arabic and English interface and report, with right-to-left layout.

## Brand Commitments

The name Aletheia. No police insignia or agency branding.

## Evidence on Hand

Measured results live in `backend/aletheia/calibration.json`. No customers, endorsements or forensic validation exist, and none may be implied.

## Accessibility

WCAG 2.2 AA (assumed). Results never rely on colour alone.
