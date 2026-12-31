# How the results were measured

These figures describe small samples of public datasets. They are not forensic validation. Test on local case material before any operational use.

## Results

| Check | Sample | Genuine | Fake | Fakes caught | Fakes missed | False alarms | Undecided | AUC |
|---|---|---|---|---|---|---|---|---|
| Synthetic voice | In-the-Wild, English | 130 | 151 | 148 | 3 | 2 | 2 | 0.998 |
| Synthetic voice | ASVspoof 2021 DF, re-compressed | 16 | 141 | 134 | 0 | 1 | 10 | 0.990 |
| Synthetic voice | ArAD, Arabic | 201 | 199 | 130 | 6 | 1 | 81 | 0.989 |
| Face manipulation | Actor videos and face swaps | 13 | 9 | 7 | 0 | 0 | 7 | 0.974 |
| Generated image | Photographs and generated images | 151 | 143 | 98 | 5 | 2 | 47 | 0.994 |

"Undecided" covers genuine and fake samples together. The examiner sees them as inconclusive.

The numbers come from `backend/aletheia/calibration.json`. The Methods page in the application reads the same file.

## Method

1. Each sample was split in two, by speaker or person where the dataset names them and by file where it does not.
2. One half set two decision points for each check. At most 1% of genuine samples in any set may score above the upper point, and at most 5% of fakes in any set may score below the lower one.
3. The other half gave the figures above, using the same decision code the product runs.
4. A score between the two points is inconclusive.

| Check | Samples used to set the decision points |
|---|---|
| Synthetic voice | 319 In-the-Wild, 125 ASVspoof 2021 DF, 400 ArAD |
| Face manipulation | 68 clips |
| Generated image | 285 pictures |

## Known limits

- The samples are small. The face check was measured on only 22 clips, so its figures are a rough indication.
- Two rules of the face check were changed after one of these 22 clips was wrongly flagged: faces under 80 pixels or on screen for under 2 seconds are not examined, and a weaker score after re-compression no longer cancels a signal unless it falls to "no signals". Both rules were settled on the other 68 clips.
- The team chose the image model and paired the two voice models after seeing results on all the voice and image samples, including these. Real use will probably do worse.
- The Arabic voice set and the image set give no speaker or source names. The same person or generator may appear in both halves.
- A face swap joins two people. The clips were split by one of them, so the other may appear in both halves.
- 12 screenshots or drawings in the image sample were skipped, as they are in the product.
- Arabic voices are left undecided far more often than English ones: 81 of 400 samples.

## Compared with the first prototype

The audio classifier in the first prototype labelled none of 950 synthetic recordings as fake in the same tests. The new application does not use it.

## Measure on your own samples

The start of [`backend/scripts/calibrate.py`](../backend/scripts/calibrate.py) explains the folder layout. The script scores your labelled samples, sets new decision points and writes the results file.

NOTICE.md lists the [source of each sample](../NOTICE.md#test-samples).
