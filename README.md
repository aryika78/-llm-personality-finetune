# Personality-Based Conversational AI — Fine-tuning Experiment

An experiment to fine-tune an LLM to replicate the conversational style of a real-world Hindi-English (Hinglish) podcast host — capturing their interview style, opinions, and natural code-switching between Hindi and English.

## Goal
Build a model that mirrors a specific speaker's natural Hinglish communication style, interview energy, and conversational personality.

## Approach
- Collected real speech data from 6 podcast transcripts + blog posts
- Cleaned and filtered transcripts using garbled text detection
- Fine-tuned **Qwen2.5-7B-Instruct** using **QLoRA** (4-bit quantization + LoRA adapters)
- Trained on Kaggle (T4 x2 GPU) using HuggingFace TRL + PEFT

## Pipeline

### 1. Data Collection
- WhisperX transcription + speaker diarization on podcast audio
- YouTube subtitle extraction
- Blog content scraping

### 2. Data Cleaning (`build_clean_dataset_v2.py`)
- Filters garbled/repeated transcription artifacts
- Merges consecutive speaker turns
- Extracts target speaker's speech with preceding context as question-answer pairs
- Deduplication across all sources

### 3. Training (`raj_finetune_notebook.ipynb`)
- Model: `Qwen/Qwen2.5-7B-Instruct`
- QLoRA: 4-bit NF4 quantization, LoRA r=16 on all attention + MLP layers
- 3 epochs, lr=2e-4, bf16, adamw_8bit optimizer
- Runs on Kaggle via CLI push

## Data Sources (6 transcripts)
| Episode Type | Speaker Role | Script |
|---|---|---|
| Interview ep 1 | Interviewer | English |
| Interview ep 2 | Interviewer | Hinglish |
| Interview ep 3 | Interviewer | Hinglish |
| Interview ep 4 | Interviewer | Partially garbled |
| Guest appearance 1 | Guest | Devanagari + English |
| Guest appearance 2 | Guest | Devanagari + English |

## Results (v5 — 103 pairs)
- Training loss: 2.78 → 1.41 (3 epochs)
- Model picks up Hinglish code-switching from limited data
- Captures interviewer style (probing questions, direct opinions)
- Needs more data (500-1000+ pairs) for consistent personality

## Key Files
| File | Purpose |
|---|---|
| `build_clean_dataset_v2.py` | Final dataset builder |
| `raj_finetune_notebook.ipynb` | Kaggle training notebook |
| `extract_new_transcripts.py` | Transcript extraction |
| `parse_subs.py` | YouTube subtitle parser |

## Tech Stack
- Python, HuggingFace Transformers, PEFT, TRL, BitsAndBytes
- WhisperX for transcription + diarization
- Kaggle (T4 x2 GPU) for training
