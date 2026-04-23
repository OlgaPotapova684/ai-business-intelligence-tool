# AI Business Intelligence Tool

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#)
[![Hugging%20Face](https://img.shields.io/badge/Hugging%20Face-Inference%20API-yellow)](#)

An **AI Business Intelligence Tool** in Python that turns long-form content into:
**a short summary**, **sentiment**, and **3 actionable topic tags** — using hosted models via the **Hugging Face Inference API** (no local model downloads).

## What it does

- **Summarization**: `IlyaGusev/rut5_base_sum_gazeta`
- **Sentiment**: `cointegrated/rubert-tiny-sentiment-balanced` (`positive` / `neutral` / `negative`)
- **Topic tagging (top 3)**: `facebook/bart-large-mnli` (zero-shot)
- **Resilience**: retries with exponential backoff on `503` and transient network errors

## Requirements

- Python 3.10+ recommended
- A Hugging Face access token (recommended)

## Quickstart

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1) Put your token into a file (recommended)

Paste your token into:

- `secrets/hf_token.txt`

This file is **gitignored** and will not be committed.

### 2) Put text into `input.txt`

Paste your long text into `input.txt`.

Then run:

```bash
python main.py --text-file input.txt
```

### Provide text as an argument

```bash
python main.py --text "Very long text goes here..."
```

### Pipe text via stdin

```bash
cat article.txt | python main.py
```

### Customize candidate tags

```bash
python main.py --text "..." --candidate-tags "finance,marketing,technology,risk,legal"
```

## Example output

```text
SUMMARY:
...

SENTIMENT:
neutral

TAGS:
- technology (0.2251)
- risk (0.1644)
- product (0.0612)
```

## Project structure

```text
core/
  hf_client.py   # Hugging Face Inference API client
main.py          # CLI entrypoint
input.txt        # local text input (you edit)
secrets/         # local secrets (gitignored token file)
```

## Notes

- This project calls hosted Hugging Face models via the Router endpoint (`router.huggingface.co`) using the `hf-inference` provider by default.
- If the API returns `503`, the client waits and retries automatically.
- Summarization requests include a `repetition_penalty` to reduce looping output.

