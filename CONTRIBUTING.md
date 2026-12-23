# Contributing

Thanks for your interest in SARVASVA.

## Setup

Follow [Getting started](README.md#getting-started) in the README. You need Groq and Sarvam AI API keys in a local `.env` file. Never commit that file.

## Good first contributions

- Wire a cloud OCR service into `perform_ocr` so the document reader works again
- Move session state and the selected language out of module globals
- Add tests for `/chat`, `/translate` and the text-chunking helper (mock the Groq and Sarvam calls)
- Pin the remaining dependencies in `requirements.txt`

## Pull requests

1. Create a branch from `main`.
2. Keep each change focused, and describe what you tested.
3. Don't include API keys, `.env` files, virtual environments or generated audio.
