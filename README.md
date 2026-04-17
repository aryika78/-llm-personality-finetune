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
- Blog content scraping

### 2. Data Cleaning (`build_clean_dataset_v2.py`)
- Filters garbled/repeated transcription artifacts using unique word ratio and phrase repetition checks
- Merges consecutive speaker turns into single responses
- Extracts target speaker's speech with full preceding context
- Skips pairs with no meaningful context

### 3. Training (`raj_finetune_notebook.ipynb`)
- Model: `Qwen/Qwen2.5-7B-Instruct`
- QLoRA: 4-bit NF4 quantization, LoRA r=16 on all attention + MLP layers
- 3 epochs, lr=2e-4, bf16, adamw_8bit optimizer
- Runs on Kaggle via CLI push

## Data Sources (6 transcripts + blogs)
| Episode Type | Speaker Role | Script |
|---|---|---|
| Interview ep 1 | Interviewer | English |
| Interview ep 2 | Interviewer | Hinglish |
| Interview ep 3 | Interviewer | Hinglish |
| Interview ep 4 | Interviewer | Partially garbled |
| Guest appearance 1 | Guest | Devanagari + English |
| Guest appearance 2 | Guest | Devanagari + English |

## Results (150 training pairs)
- Training loss: 2.78 → 1.41 (3 epochs)
- Model picks up Hinglish code-switching from limited data
- Captures interviewer style (probing questions, direct opinions)

## Key Files
| File | Purpose |
|---|---|
| `build_clean_dataset_v2.py` | Dataset builder — extracts and cleans training pairs from transcripts |
| `raj_finetune_notebook.ipynb` | Kaggle training notebook — QLoRA fine-tuning + inference |

## Tech Stack
- Python, HuggingFace Transformers, PEFT, TRL, BitsAndBytes
- WhisperX for transcription + diarization
- Kaggle (T4 x2 GPU) for training
