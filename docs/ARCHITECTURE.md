# Architecture

SARVASVA is a single Flask application (`main.py`) that serves a one-page web UI and a small JSON API. It calls two external services: **Groq** for the language model and **Sarvam AI** for translation and speech. A separate Telegram bot (`final/bot2.py`) runs the same interview flow using Gemini.

## Components

```mermaid
flowchart TB
    subgraph Client
        UI[templates/index.html<br/>language picker, chat, mic, theme toggle]
        TG[Telegram app]
    end
    subgraph Server["Flask app (main.py)"]
        CHAT[/chat/]
        TRANS[/translate/]
        STT[/speech-to-text/]
        TTS[/text-to-speech/]
        DOC[/read-document/]
        LANG[/set-language/]
    end
    subgraph Bot["final/bot2.py"]
        BOT[python-telegram-bot handlers]
    end
    GROQ[(Groq<br/>llama-3.3-70b-versatile)]
    GEM[(Google Gemini<br/>gemini-1.5-flash)]
    SARVAM[(Sarvam AI<br/>mayura:v1, saarika:v2, bulbul:v2)]

    UI --> CHAT & TRANS & STT & TTS & DOC & LANG
    CHAT --> GROQ
    DOC --> GROQ
    TRANS & STT & TTS --> SARVAM
    TG --> BOT
    BOT --> GEM
    BOT --> SARVAM
```

## Request flow: one chat turn

```mermaid
sequenceDiagram
    actor U as User
    participant UI as Web UI
    participant F as Flask
    participant G as Groq
    participant S as Sarvam

    U->>UI: speaks (or types) in Kannada
    UI->>F: POST /speech-to-text (audio)
    F->>S: saarika:v2
    S-->>F: transcript
    UI->>F: POST /translate (kn-IN → en-IN)
    F->>S: mayura:v1
    UI->>F: POST /chat {message, session_id}
    F->>G: session history + system prompt
    G-->>F: next question or final assessment (English)
    UI->>F: POST /translate (en-IN → kn-IN)
    F->>S: mayura:v1 (chunked if long)
    UI->>F: POST /text-to-speech
    F->>S: bulbul:v2, Kannada voice
    S-->>UI: audio
```

## Design notes

| Decision | Why | Trade-off |
| --- | --- | --- |
| The LLM works in English, and translation happens at the edges | One prompt to maintain, and the strongest model quality is in English | Two extra translation calls per turn add latency |
| Long texts split at sentence boundaries (about 950 characters) | Stays under the translation API's input limit | A sentence split can occasionally lose context |
| One configured TTS voice per language | Natural voice for each language | Voice names are hard-coded in `main.py` |
| Final assessment triggered by the word "eligib" or after 15 questions | A simple, predictable end to the interview | Keyword matching is brittle |
| Session state in an in-memory dict | No database needed for a demo | Lost on restart, and not shared across serverless instances |
| OCR stubbed out | Vercel has no Tesseract or Poppler binaries | The document reader is disabled until a cloud OCR is added |

## Known gaps

- The selected language (`lang`) is a module-level global shared by all users.
- `/chat` returns exception details in error responses.
- There are no automated tests.
- `loan-app/` is an independent experiment (Express on port 5000 calling OpenRouter), and isn't wired into the main app.
