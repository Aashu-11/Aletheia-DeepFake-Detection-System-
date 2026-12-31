# Architecture

Aletheia runs as one FastAPI service, two worker processes and a static web app on a single machine. The database is SQLite. Models run locally, and the assistant's language model is served by Ollama on the same machine.

```mermaid
flowchart TB
  web["Web app: React, TypeScript"] -->|"/api"| api["API: FastAPI"]
  api --> db[("SQLite: cases, runs, reviews, activity record")]
  api --> files[("Evidence store: read-only originals, named by SHA-256")]
  api --> pdf["PDF report"]
  api --> assistant["Assistant: checks every sentence"]
  assistant --> ollama["Ollama, local"]
  db --> light["Light worker: file details, text in images, messages"]
  db --> model["Model worker: voice, faces, generated images, speech"]
  light --> files
  model --> files
  model --> weights["Pinned model files"]
```

## From file to result

1. **Intake.** An upload is hashed while it is written to a holding folder. The type is read from the content. Programs, archives and documents are refused.
2. **Storage.** An accepted file moves to a path named by its hash and becomes read-only.
3. **Queue.** The checks that suit the file type are added to a queue in the database.
4. **Check.** A worker claims a run, hashes the original again, checks the model files against their pinned hashes and runs the check.
5. **Result.** The result holds a summary, links to exact places in the file, limits, warnings and the model versions used. Running a check again adds a new run and keeps the old one.

## When something goes wrong

- Each worker sends a heartbeat. If it stops, the run goes back to the queue once. If that happens again, the run is marked as failed with a reason.
- A check that runs longer than 15 minutes is stopped and marked as failed.
- A worker that crashes is started again with a growing delay. The API and the other worker carry on.
- A failed check stays visible in the case and in the report. An examiner must give a reason before the report can be released.

## How a decision point works

Each detector gives a score. Two points turn it into a result: signals found above the upper one, no signals found below the lower one, and inconclusive between them. The voice, face and generated image checks score a re-compressed copy as well, because messaging apps re-compress files. [How this was measured](results.md) explains how the points were chosen.

## The assistant

The language model never sees the files. It receives a list of recorded facts, each with an id, and proposes short sentences that cite those ids. The server then removes a sentence when it:

- cites something that does not exist, or reports a finding with no source
- contains a number that is not in its sources
- states a result that differs from the recorded one, such as "no signals" for a check that never ran
- describes a phone number, bank account or email address that its sources do not mention
- calls a file fake or genuine, or claims proof

These are pattern checks, not understanding, so a sentence can pass and still be badly worded. That is why the sources are shown. If the language model is missing or nothing passes, the assistant lists the recorded results.

Text from evidence reaches the model marked as data. If instructions inside it mislead the model, its sentences still have to pass the checks above.

## Security

- Passwords are hashed with Argon2. Accounts lock for 15 minutes after 5 failed attempts.
- Sessions use a cookie that scripts cannot read, and changes need a separate token.
- Roles decide what a person may do. Case membership decides which cases they see.
- Sign-ins, uploads, checks, decisions, questions, downloads and releases are written to a record where each entry includes the hash of the one before it. `verify-audit` finds edits and gaps. It cannot detect someone with full access to the machine rebuilding the whole record, so keep a copy of the latest hash elsewhere.
- The service listens on 127.0.0.1 by default. Put it behind HTTPS and set `ALETHEIA_SECURE_COOKIES=true` before opening it to a network.

## Choices worth knowing

| Choice | Reason | Cost |
|---|---|---|
| Queue in the database | One thing to install and back up | Suits one machine, not a cluster |
| One worker for all large models | They share an 8 GB graphics card | Large checks run one at a time |
| Results from separate checks are not merged | A single number hides which check found what | The examiner reads several results |
| No check for AI-written text | We found no detector we would trust on short Arabic and English messages | The product does not answer that question |

## Code map

| Path | Contents |
|---|---|
| `backend/aletheia/checks/` | One module for each check |
| `backend/aletheia/detectors/` | Model code and the pinned model list |
| `backend/aletheia/routing.py`, `store.py`, `audit.py` | File identification, evidence storage and the activity record |
| `backend/aletheia/jobs.py` | Queue, workers and retries |
| `backend/aletheia/facts.py`, `entities.py` | Details found in text, and comparison across files |
| `backend/aletheia/assistant.py`, `report.py` | Assistant and PDF report |
| `backend/tests/` | Tests for access, evidence, decisions, workers, reports, languages and the assistant |
| `web/src/` | React interface |
