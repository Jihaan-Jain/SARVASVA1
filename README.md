<div align="center">

# SARVASVA (सर्वस्व)

**A multilingual voice and text loan assistant for Indian users.**
Talk to it in Hindi, Tamil, Kannada or seven other Indian languages. It asks about your loan step by step, then tells you whether you are likely eligible, what to fix and which documents to prepare.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.0-000000?logo=flask&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Llama_3.3_70B_(Groq)-F55036)
![Sarvam AI](https://img.shields.io/badge/Speech_%26_Translation-Sarvam_AI-6C47FF)
![Telegram](https://img.shields.io/badge/Bot-Telegram-26A5E4?logo=telegram&logoColor=white)

[Demo video](https://drive.google.com/file/d/19Y-WtDmbcXi07LdHjwKukSdD2rwqwn2-/view?usp=sharing) · [How it works](#how-it-works) · [Run it locally](#getting-started) · [Architecture](docs/ARCHITECTURE.md)

<img src="docs/assets/screenshots/01-language.png" width="820" alt="SARVASVA language selection screen with ten Indian languages">

</div>

---

## The problem

Loan information in India is mostly written in English banking jargon, while a large share of borrowers are more comfortable in their own language. First-time applicants often don't know whether they qualify, which documents they need, or why they were rejected.

## What SARVASVA does

SARVASVA is a conversational assistant that runs a loan-eligibility interview in the user's language, by text or by voice:

1. The user picks one of **10 languages**: English, Hindi, Tamil, Telugu, Kannada, Malayalam, Marathi, Bengali, Gujarati and Punjabi.
2. The assistant asks **one question at a time**: loan type, amount, tenure, age, income, credit score and so on.
3. When the user asks about eligibility (or after 15 answers), it gives a **structured assessment**:
   - likely eligible or not, with reasons
   - if eligible: application steps and a document checklist
   - if not: what to improve, and alternative options
4. Every reply is **translated** into the chosen language and can be **read aloud**.

The same flow is also available as a **Telegram bot**.

## Features

| Feature | Status | Where |
| --- | --- | --- |
| Step-by-step eligibility interview with a final assessment | ✅ Working | `main.py` → `/chat` |
| Replies in 10 Indian languages (long texts are split into chunks) | ✅ Working | `/translate` |
| Voice input (speech to text) | ✅ Working | `/speech-to-text` |
| Voice output with a native speaker voice per language | ✅ Working | `/text-to-speech` |
| Light and dark themes | ✅ Working | `templates/index.html` |
| Telegram bot with voice replies | ✅ Prototype | `final/bot2.py` |
| Loan document reader: upload a document, get a plain-language explanation read aloud | ⚠️ Partial: endpoint and UI exist, but OCR is disabled in the current build (see [Limitations](#limitations)) | `/read-document` |
| Standalone eligibility form (Express + OpenRouter) | 🧪 Early experiment | `loan-app/` |

## Screenshots

| Chat (light) | Chat (dark) |
| --- | --- |
| <img src="docs/assets/screenshots/02-chat-light.png" alt="Chat screen in light theme with Hindi selected"> | <img src="docs/assets/screenshots/03-chat-dark.png" alt="Chat screen in dark theme"> |

<sub>Captured from a local run. The header ("CreditBot") cycles through scripts of the supported languages.</sub>

## How it works

```mermaid
flowchart LR
    U[User<br/>text or voice] --> FE[Web UI<br/>templates/index.html]
    FE -- audio --> STT[/speech-to-text/]
    STT --> SA1[Sarvam saarika:v2]
    FE -- message --> CHAT[/chat/]
    CHAT --> G[Groq<br/>Llama 3.3 70B]
    CHAT -- English reply --> TR[/translate/]
    TR --> SA2[Sarvam mayura:v1]
    TR -- reply in user's language --> FE
    FE -- read aloud --> TTS[/text-to-speech/]
    TTS --> SA3[Sarvam bulbul:v2]
```

- **Conversation:** `/chat` keeps a per-session message history and a system prompt that asks for details one at a time. When the user asks about eligibility, or after 15 questions, it adds an instruction to produce the final assessment.
- **Language:** the model works in English. Replies are translated with Sarvam `mayura:v1`; texts over about 950 characters are split at sentence boundaries first.
- **Voice:** speech is transcribed with Sarvam `saarika:v2`. Replies are spoken with `bulbul:v2`, using a configured voice for each language.

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Technology |
| --- | --- |
| Backend | Python, Flask 2.0, Flask-CORS |
| LLM | Llama 3.3 70B via Groq (web app); Gemini 1.5 Flash (Telegram bot) |
| Speech and translation | Sarvam AI: `saarika:v2` (STT), `bulbul:v2` (TTS), `mayura:v1` (translation) |
| Frontend | Single-page HTML, CSS and JavaScript |
| Bot | python-telegram-bot |
| Deployment config | Vercel (`vercel.json`) |

## Getting started

### Prerequisites

- Python 3.10 or newer
- A [Groq](https://console.groq.com) API key and a [Sarvam AI](https://www.sarvam.ai) API key

### Run the web app

```bash
git clone https://github.com/Jihaan-Jain/SARVASVA1.git
cd SARVASVA1

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env        # then add your two API keys
```

Start the server. The app is a Flask module (`main.py`) with no `__main__` block, so use the Flask CLI:

```bash
# macOS/Linux
FLASK_APP=main flask run

# Windows PowerShell
$env:FLASK_APP = "main"; flask run
```

Open http://127.0.0.1:5000, pick a language and start chatting. The app stops at startup if either API key is missing.

### Environment variables

| Variable | Required | Used for |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Chat responses and document explanations |
| `SARVAM_API_KEY` | Yes | Translation, speech to text, text to speech |

### Telegram bot (optional)

`final/bot2.py` is the most complete bot version (`bot.py` and `bot1.py` are earlier iterations). It needs `python-telegram-bot` and `google-generativeai` (and optionally `pydub` for merging audio clips), which are not in `requirements.txt`, plus a Telegram bot token, a Gemini API key and a Sarvam API key configured at the top of the script.

```bash
pip install python-telegram-bot google-generativeai pydub
python final/bot2.py
```

## API

| Method | Endpoint | Body | Returns |
| --- | --- | --- | --- |
| `POST` | `/chat` | `{message, session_id, reset?}` | `{response, questions_asked, assessment_provided}` |
| `POST` | `/translate` | `{input, source_language_code, target_language_code, ...}` | `{translated_text}` |
| `POST` | `/speech-to-text` | multipart `audio` (wav, mp3, ogg, m4a, webm) | transcript |
| `POST` | `/text-to-speech` | `{inputs: [text], target_language_code}` | audio file |
| `POST` | `/set-language` | `{language_code}` | confirmation |
| `POST` | `/read-document` | multipart `document` | explanation (OCR currently disabled) |

## Project structure

```text
SARVASVA1/
├── main.py                 # Flask app: chat, translation, speech, document reader
├── templates/index.html    # Single-page web UI
├── static/images/          # Backgrounds and favicon
├── final/                  # Telegram bot (bot2.py is the latest version)
├── loan-app/               # Early Express + vanilla JS experiment
├── vercel.json             # Vercel deployment config
├── requirements.txt
└── docs/                   # Architecture notes and screenshots
```

## Limitations

This started as a hackathon project, and these are the known gaps:

- **OCR is disabled.** `perform_ocr` in `main.py` was replaced with a stub so the app runs on Vercel, which has no Tesseract or Poppler. The document reader returns an error until a cloud OCR service is wired in.
- **Eligibility comes from the LLM.** There is no rule engine or credit model, so treat the assessment as guidance, not a lending decision.
- **State lives in memory.** Chat sessions are held in a Python dict, and the selected language is a single global. Both reset on restart and are shared across users, so this isn't production-ready for many concurrent users.
- **No automated tests yet.**
- **The hosted demo is currently offline.** The Vercel URL returns an error. Use the demo video or run it locally.

## Roadmap

These ideas came out of the original pitch. **None of them is implemented in this repository yet:**

- Gold-backed loans with digital certificates for household gold
- Side-by-side loan comparison across banks (rates, fees, EMIs)
- A "credit coach" that shows how savings and repayments change eligibility
- An EMI simulator that shows the monthly impact before you borrow
- Cloud OCR to re-enable the document reader

## Team

- [Jihaan Jain](https://github.com/Jihaan-Jain)
- [Sinchana M S](https://github.com/Sinchana-M-S)

Built with [Sarvam AI](https://www.sarvam.ai) for Indian-language speech and translation, and [Groq](https://groq.com) for fast LLM inference.
