# User guide

This guide follows one case from the first file to the released report. The case is made up: the voice note is a computer voice, and the receipt and chat were written for the demo.

## Who does what

| Role | Can do |
|---|---|
| Officer | Open a case, add files, run checks, add colleagues to the case, prepare a draft report |
| Examiner | Everything an officer can do, and record a decision on a result |
| Supervisor | Everything an examiner can do, and write the overall opinion and release a report |
| Administrator | Create accounts and check the activity record |

People see only the cases they have been added to.

## 1. Open a case and add the files

Choose **New case**, then add the files. Say whether each one is the original or a forwarded copy if you know, because forwarding removes details that some checks rely on.

| Kind | Formats |
|---|---|
| Sound | WAV, MP3, M4A, AAC, OGG, Opus, FLAC, AMR |
| Video | MP4, MOV, M4V, MKV, WebM, AVI, 3GP |
| Pictures | JPEG, PNG, WebP, HEIC, AVIF, TIFF, BMP, GIF |
| Messages | Plain text, including exported chats |

Files can be up to 500 MB. Programs, archives, Office documents and PDFs are refused. The type is read from the content, so a renamed file is still recognised.

Each file is hashed and locked before any check reads it. Checks start on their own and the page updates as they finish.

<img src="images/cases.webp" alt="The list of cases, showing how many results still need review and which cases have a released report.">

## 2. Look at the results

Pick a file on the left. Its results are on the right, and the file itself is in the middle.

<img src="images/voice.webp" alt="A voice note open with its results, spectrogram, timeline and transcript.">

| Result | Meaning |
|---|---|
| Signals found | The check found traces of manipulation or synthesis. This is a reason to look closer, not proof. |
| No signals found | The check found no traces. The file may still be fake. |
| Inconclusive | The score falls between the two decision points, or the material is too weak to judge. |
| Information | The check reports details, such as a transcript, and does not look for manipulation. |
| Does not apply | The check has nothing to work on, such as a face check on a receipt. |
| Failed | The check did not finish. The reason is shown and you can run it again. |

Small labels such as **E1 00:07.1** are links. Choose one to jump to that second, frame, box or line.

<img src="images/receipt.webp" alt="A receipt with the amount boxed on the picture and marked in the text that was read from it.">

**Method and limits** under each result shows the model, its version, the decision points and what the check cannot do.

## 3. Compare the files

**Across files** lists amounts, accounts, phone numbers and links that appear in more than one file, and amounts that differ. A match or a difference is something to ask about. It does not show that a file is fake.

<img src="images/across-files.webp" alt="Three comparisons: a difference in amounts, a matching amount and a matching bank account.">

## 4. Ask the assistant

Ask in English or Arabic, for example "Which parts of the voice note should I listen to, and do the amounts agree?" The assistant uses only what is recorded in the case and links to its sources. Sentences that fail the source check are removed, and the answer says how many. Open the links before relying on an answer, because the wording can still be wrong.

<img src="images/assistant.webp" alt="An answer from the assistant with links to its sources.">

## 5. Record a decision

An examiner opens each result that needs a person, listens or looks, then chooses **Agree with the result**, **Disagree with the result**, **Cannot be decided** or **Needs a specialist** and writes what they saw or heard. A new decision is added below the earlier one, so nothing is overwritten.

## 6. Prepare and release the report

A supervisor writes the overall opinion. The software never fills it in. Anyone on the case can prepare a draft in English or Arabic, and the page lists what still blocks the release. A supervisor who did not prepare the draft then releases it.

<img src="images/report.webp" alt="The Report page with the overall opinion, the released report and an earlier version marked as replaced.">

<img src="images/reports.webp" alt="The first page of the report in English and in Arabic.">

Releasing a new version marks the older one as replaced. Both stay available.

## 7. Check the record

**Activity** lists what was done in the case, by whom and when. **Compare with fingerprint** hashes the stored original again and compares it with the hash recorded when the file arrived.

<img src="images/activity.webp" alt="The Activity page with the original files, their hashes and the record of actions.">

To check the whole activity record for edited or missing entries:

```
cd backend
uv run python -m aletheia verify-audit
```

## Methods page

**Methods** shows how each check was measured, with its limits. Read it before explaining a result to anyone outside the team.

<img src="images/methods.webp" alt="The Methods page with measured results for each check.">
