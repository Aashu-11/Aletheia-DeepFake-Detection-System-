# Aletheia

A case workspace for suspected fake media, built for the Detection & Analysis track of the Dubai Police DeepfakeX Challenge.

An officer adds the files from a complaint: voice notes, videos, pictures, screenshots and chat exports. Separate checks run on each file. An examiner sees which second, face or line led to each result and records a decision. A supervisor who did not prepare the report releases it. The interface and the PDF report work in English and Arabic.

Everything runs on one machine. Case files are never sent to an outside service.

## What it does

| Area | What the examiner gets |
|---|---|
| Synthetic voice | A score for each part of a recording from two models, with a second pass on a re-compressed copy |
| Face manipulation | A separate result for each person and moment in a video or picture |
| Generated image | A result for the whole picture. Screenshots and documents are marked as not examined. |
| File details | Format, dates, editing software and Content Credentials |
| Transcript and text in images | Speech and text with times or positions, in English and Arabic |
| Across files | Amounts, account numbers, phone numbers and links that match or disagree |
| Assistant | Answers from recorded results, with a source for each sentence |
| Report | A bilingual PDF with file hashes, results, limits, decisions and the activity record |

## Rules the software enforces

- There is no overall score for a case.
- "No signals found" is never shown as "genuine".
- A check that failed, did not apply or could not decide stays visible.
- Originals are stored read-only and their SHA-256 is checked again before use.
- Every action goes into a hash-chained record. `verify-audit` finds an edited or missing entry.
- A report cannot be released while a signal is unreviewed or a failed check has no written reason.
- The person who prepared a report cannot release it.
- The assistant's sentences are checked against the recorded results. Unsupported ones are removed.

## Measured results

| Check | Sample | Genuine | Fake | Fakes caught | Fakes missed | False alarms | Undecided | AUC |
|---|---|---|---|---|---|---|---|---|
| Synthetic voice | In-the-Wild, English | 130 | 151 | 148 | 3 | 2 | 2 | 0.998 |
| Synthetic voice | ASVspoof 2021 DF, re-compressed | 16 | 141 | 134 | 0 | 1 | 10 | 0.990 |
| Synthetic voice | ArAD, Arabic | 201 | 199 | 130 | 6 | 1 | 81 | 0.989 |
| Face manipulation | Actor videos and face swaps | 13 | 9 | 7 | 0 | 0 | 7 | 0.974 |
| Generated image | Photographs and generated images | 151 | 143 | 98 | 5 | 2 | 47 | 0.994 |

These are the samples that were not used to set the decision points. Read them with these limits in mind:

- The samples are small. The face check was measured on only 22 clips, so its figures are a rough indication.
- Two rules of the face check were changed after one of these 22 clips was wrongly flagged: faces under 80 pixels or on screen for under 2 seconds are not examined, and a weaker score after re-compression no longer cancels a signal unless it falls to "no signals". Both rules were settled on the other 68 clips.
- The team chose the image model and paired the two voice models after seeing results on all the voice and image samples, including these. Real use will probably do worse.
- The Arabic voice set and the image set give no speaker or source names. The same person or generator may appear in both halves.
- A face swap joins two people. The clips were split by one of them, so the other may appear in both halves.
- 12 screenshots or drawings in the image sample were skipped, as they are in the product.
- "Undecided" results are shown to the examiner as inconclusive. They are not counted as caught or missed.
- This is not forensic validation. Test on local case material before any operational use.

The audio classifier in the first prototype labelled none of 950 synthetic recordings as fake in the same tests. It is not used here.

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

Open http://127.0.0.1:8420 and sign in. Create the other accounts under People. Roles are officer, examiner, supervisor and admin.

The assistant needs [Ollama](https://ollama.com) with `ollama pull qwen3.5:4b`. Without it, the assistant lists the recorded results instead.

On Windows, keep the project in a short path such as `C:\aletheia`. The CUDA libraries fail to load with error 206 when the full path is too long. You can also put the environment elsewhere by setting `UV_PROJECT_ENVIRONMENT`.

### Settings

Set these as environment variables or in `backend/.env`.

| Name | Default | Meaning |
|---|---|---|
| `ALETHEIA_DATA_DIR` | `backend/data` | Database, evidence and reports |
| `ALETHEIA_MODEL_DIR` | `backend/models` | Model files |
| `ALETHEIA_DEVICE` | `auto` | `cuda` or `cpu` |
| `ALETHEIA_SECURE_COOKIES` | `false` | Set to `true` when serving over HTTPS |
| `ALETHEIA_LLM_MODEL` | `qwen3.5:4b` | Ollama model for the assistant |
| `ALETHEIA_LLM_ENABLED` | `true` | Turns the assistant's language model off |

## Tests

```
cd backend
uv run pytest
```

To measure the detectors on your own labelled samples and set new decision points, see the top of `backend/scripts/calibrate.py`.

## Layout

| Path | Contents |
|---|---|
| `backend/aletheia/checks/` | One module for each check |
| `backend/aletheia/detectors/` | Model code and the pinned model list |
| `backend/aletheia/store.py`, `audit.py` | Evidence storage and the activity record |
| `backend/aletheia/jobs.py` | Job queue, worker processes and retries |
| `backend/aletheia/assistant.py`, `report.py` | Assistant and PDF report |
| `web/src/` | React interface |
| Other folders | The first prototype, kept for reference. The new application does not use it. |

## Licensing

[NOTICE.md](NOTICE.md) lists every model, font and code source. This repository has no licence of its own yet. Part of the first prototype comes from a project that states no licence, and part is GPL-3.0. Settle both before publishing or distributing the repository.
