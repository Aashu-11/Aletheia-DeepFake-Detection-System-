<p align="center">
  <img src="docs/images/cover.webp" alt="The Aletheia case workspace on a desktop in English and on a phone in Arabic. A voice note is open with its spectrogram, timeline and transcript.">
</p>

<p align="center">
  A case workspace for suspected fake voices, videos, pictures and messages.<br>
  Built for the Detection &amp; Analysis track of the Dubai Police DeepfakeX Challenge.
</p>

<p align="center">
  <a href="#see-it-work">See it work</a> |
  <a href="#measured-results">Measured results</a> |
  <a href="#set-up">Set up</a> |
  <a href="docs/guide.md">User guide</a> |
  <a href="docs/architecture.md">Architecture</a>
</p>

# Aletheia

A number such as "87% fake" is hard to defend. It does not say which second, which face or which line, and it does not say what was never checked.

Aletheia takes a complaint from the first file to a released report, and every result opens at the place it came from. An officer adds the files. Separate checks run on each one. An examiner listens, looks and records a decision. A supervisor who did not prepare the report releases it.

- **It shows the place.** Results open at the second, frame, face or line that caused them.
- **It compares the whole complaint.** An amount spoken in a voice note is matched against the chat and the receipt.
- **It says what it does not know.** Checks that failed, did not apply or could not decide stay on screen.
- **It keeps people in charge.** There is no overall case score, and the software never writes the conclusion.
- **It stays on your machine.** Case files are never sent to an outside service.
- **It works in Arabic and English**, from the interface to the PDF report.

## See it work

<img src="docs/images/walkthrough.gif" alt="Six steps: a voice note is marked, the spoken amount is opened, the files are compared, the different amount is boxed on the receipt, the assistant answers with sources, and the report is released.">

This is a made-up case. The voice note comes from a computer voice, and the receipt and chat were written for the demo.

### A voice, second by second

Two models score each part of the recording and a second pass runs on a re-compressed copy. The transcript marks amounts and wording that shows urgency, secrecy or a payment request.

<img src="docs/images/voice.webp" alt="A voice note marked with signals of synthetic speech, with a spectrogram, a score over time, and a transcript where the amount and the pressure wording are underlined.">

### Details that do not add up

The voice note and the chat ask for AED 48,000. The receipt says AED 45,000. The bank account in the chat and on the receipt is the same. Aletheia reads speech, Arabic and English messages and text in pictures, then lists what matches and what differs.

<img src="docs/images/across-files.webp" alt="The Across files page: two files say AED 48,000 and one says AED 45,000, and the same bank account appears in two files.">

### Every person in a video, separately

Each face gets its own result and its own timeline. Faces that are too small or too brief are shown as not examined.

<img src="docs/images/face.webp" alt="A video with one face marked for manipulation, a timeline of marked frames, and the examiner's decision form. Faces are blurred.">

The faces are blurred here because the clip shows a real actor. They are not blurred in the application.

### An assistant that has to cite

The assistant runs on the same machine. Before a sentence is shown, the server checks that its sources exist and that its numbers and stated results match them. Sentences that fail are removed and counted. It can still word something badly, so each finding keeps a link to its source.

<img src="docs/images/assistant.webp" alt="The assistant answering a question about a voice note and the amounts, with links to the source of each finding.">

### A report someone can stand behind

The PDF holds the file hashes, results, limits, decisions and the activity record. It cannot be released while a signal or an inconclusive result is unreviewed, and the person who prepared it cannot release it.

<img src="docs/images/reports.webp" alt="The first page of the same report in English and in Arabic, side by side.">

### Arabic from right to left, on a desk or a phone

<img src="docs/images/arabic.webp" alt="The same case in Arabic on a desktop and on a phone.">

## What it checks

| Check | What the examiner gets |
|---|---|
| Synthetic voice | A score for each part of a recording from two models, with a second pass on a re-compressed copy |
| Face manipulation | A separate result for each person and moment in a video or picture |
| Generated image | A result for the whole picture. Screenshots and documents are marked as not examined. |
| File details | Format, dates, editing software and Content Credentials |
| Transcript and text in images | Speech and text with times or positions, in English and Arabic |
| Across files | Amounts, account numbers, phone numbers and links that match, and amounts that differ |

## Rules the software enforces

- There is no overall score for a case.
- "No signals found" is never shown as "genuine".
- A check that failed, did not apply or could not decide stays visible.
- Originals are stored read-only and their SHA-256 is checked again before use.
- Uploads, checks, decisions, questions, downloads and releases go into a hash-chained record. `verify-audit` finds an edited or missing entry.
- A report cannot be released while a signal or an inconclusive result is unreviewed, or a failed check has no written reason.
- The person who prepared a report cannot release it.

## Measured results

| Check | Sample | Genuine | Fake | Fakes caught | Fakes missed | False alarms | Undecided | AUC |
|---|---|---|---|---|---|---|---|---|
| Synthetic voice | In-the-Wild, English | 130 | 151 | 148 | 3 | 2 | 2 | 0.998 |
| Synthetic voice | ASVspoof 2021 DF, re-compressed | 16 | 141 | 134 | 0 | 1 | 10 | 0.990 |
| Synthetic voice | ArAD, Arabic | 201 | 199 | 130 | 6 | 1 | 81 | 0.989 |
| Face manipulation | Actor videos and face swaps | 13 | 9 | 7 | 0 | 0 | 7 | 0.974 |
| Generated image | Photographs and generated images | 151 | 143 | 98 | 5 | 2 | 47 | 0.994 |

These samples were not used to set the decision points. "Undecided" results reach the examiner as inconclusive and are not counted as caught or missed.

The samples are small, and the face check was measured on only 22 clips. The team also saw results on these samples while choosing models, and changed two face rules after one of the clips was wrongly flagged, so real use will probably do worse. This is not forensic validation. [How this was measured](docs/results.md) gives the full method and every known limit.

## How it fits together

```mermaid
flowchart LR
  files["Voice, video, pictures, messages"] --> intake["Intake: identify, hash, store read-only"]
  intake --> queue["Job queue"]
  queue --> light["File details, text in images, messages"]
  queue --> model["Voice, faces, generated images, speech"]
  light --> across["Compare across files"]
  model --> across
  across --> examiner["Examiner reviews and decides"]
  examiner --> supervisor["Supervisor releases the report"]
  intake -.-> record[("Hash-chained activity record")]
  examiner -.-> record
  supervisor -.-> record
```

The backend is FastAPI and SQLite with separate worker processes, so a check that crashes takes down only its own worker. The interface is React and TypeScript. [Architecture](docs/architecture.md) covers the parts and the reasons behind them.

## Set up

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Node 22 and about 5 GB for the models. An NVIDIA card with 8 GB is recommended.

```
cd backend
uv sync
uv run python -m aletheia fetch-models
uv run python -m aletheia user admin --name "Your name" --role admin

cd ../web
npm ci
npm run build

cd ../backend
uv run python -m aletheia serve
```

Open http://127.0.0.1:8420 and sign in. Create the other accounts under People. Roles are officer, examiner, supervisor and admin. The [user guide](docs/guide.md) walks through a first case.

The assistant needs [Ollama](https://ollama.com) with `ollama pull qwen3.5:4b`. Without it, the assistant lists the recorded results instead.

On Windows, keep the project in a short path such as `C:\aletheia`. The CUDA libraries fail to load with error 206 when the full path is too long. You can also put the environment elsewhere by setting `UV_PROJECT_ENVIRONMENT`.

### Settings

Set these as environment variables or in `backend/.env`.

| Name | Default | Meaning |
|---|---|---|
| `ALETHEIA_DATA_DIR` | `backend/data` | Database, evidence and reports |
| `ALETHEIA_MODEL_DIR` | `backend/models` | Model files |
| `ALETHEIA_PORT` | `8420` | Port of the web app and API |
| `ALETHEIA_DEVICE` | `auto` | `cuda` or `cpu` |
| `ALETHEIA_SECURE_COOKIES` | `false` | Set to `true` when serving over HTTPS |
| `ALETHEIA_LLM_MODEL` | `qwen3.5:4b` | Ollama model for the assistant |
| `ALETHEIA_LLM_ENABLED` | `true` | Turns the assistant's language model off |

### Tests

```
cd backend
uv run pytest
```

## Repository

| Path | Contents |
|---|---|
| `backend/` | API, checks, workers, assistant, report and tests |
| `web/` | React interface. See [web/README.md](web/README.md). |
| `docs/` | [User guide](docs/guide.md), [architecture](docs/architecture.md), [results](docs/results.md) and images |
| Other folders | The first prototype, kept for reference. The new application does not use it. |

## Licensing

[NOTICE.md](NOTICE.md) lists every model, font and code source. This repository has no licence of its own yet. Part of the first prototype comes from a project that states no licence, and part is GPL-3.0. Both must be settled before the repository can be offered under a licence.
