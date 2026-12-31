# Third-party components

Aletheia (`backend/` and `web/`) is built from the components below. Model weights are not stored in this repository: `python -m aletheia fetch-models` downloads them from their publishers and checks a pinned hash.

## Models

| Used for | Model | Licence stated by the publisher |
|---|---|---|
| Synthetic voice | [Ishiki-Deepfake-0.5 Compact](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Ishiki-Deepfake-0.5-Compact) | MIT |
| Synthetic voice | [voice-deepfake-guard-base](https://huggingface.co/Tamarillo/voice-deepfake-guard-base) | Apache-2.0 |
| Face manipulation | [GenD CLIP ViT-L/14, trained on FF++](https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF) | MIT |
| Finding faces | [YuNet 2023mar](https://huggingface.co/opencv/face_detection_yunet) | MIT |
| Generated images | [Community Forensics frontier detector 2026-08](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08) | MIT |
| Transcripts | [Whisper large-v3-turbo, CTranslate2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) | MIT |
| Text in images | [PP-OCRv5 mobile through RapidOCR](https://www.modelscope.cn/models/RapidAI/RapidOCR) | Apache-2.0 |

The assistant uses a language model served by Ollama on the same machine. The default is `qwen3.5:4b`, which is installed separately under its own terms.

A model's licence covers its weights. The data it was trained on can carry separate terms, for example research-only access to FaceForensics++. Check these before any use beyond a competition or research.

## Code and fonts in this repository

| Path | Source | Licence |
|---|---|---|
| `backend/aletheia/detectors/vendor/ishiki/` | ishiki-labs/ishiki-deepfake-0.5 | MIT |
| `backend/aletheia/fonts/` | IBM Plex Sans Arabic | SIL Open Font License 1.1, in `OFL.txt` |
| `web/src/components/bits/` | React Bits | MIT with the Commons Clause, in `LICENSE.md`. It may not be resold as a component library. |
| `web/src/components/ui/` | shadcn/ui | MIT |

Python and npm packages are listed with exact versions in `backend/uv.lock` and `web/package-lock.json`. They keep their own licences.

## Earlier prototype

The files outside `backend/` and `web/` belong to the first version of this project. The new application does not import any of them.

| Path | Source | Licence |
|---|---|---|
| `deep_fake_detect/`, `data_utils/`, `utils.py` and the video code | [pratikpv/mri_gan_deepfake](https://github.com/pratikpv/mri_gan_deepfake) | No licence found, so permission is needed to redistribute it |
| `Image Deepfake Detector/` | [Mainakdeb/deepfake-shield](https://github.com/Mainakdeb/deepfake-shield) | Apache-2.0 |
| `Image Deepfake Detector/isplutils/`, `blazeface/`, `architectures/` | [polimi-ispl/icpr2020dfdc](https://github.com/polimi-ispl/icpr2020dfdc) | GPL-3.0 |
| `Text DeepFake Detector/`, `svm_model.joblib` | Not recorded | Not known |

## Pictures in the documentation

The pictures in `docs/images/` are screenshots of the application. The demo voice note is a Windows computer voice, and the receipt, chat, names and case details are invented. `face.webp` shows a clip from angads24/deepfake-video, listed below, with every face blurred.

## Test samples

No test samples are stored here. The figures in the README were measured on small random samples of In-the-Wild, ASVspoof 2021 DF, ArAD, [ai-generated-image-detection-benchmark](https://huggingface.co/datasets/emiliiia/ai-generated-image-detection-benchmark), and [angads24/deepfake-video](https://huggingface.co/datasets/angads24/deepfake-video) (CC BY-SA 4.0 as stated there).
