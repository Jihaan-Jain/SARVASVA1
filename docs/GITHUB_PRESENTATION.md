# GitHub presentation checklist

Settings for the repository page. These are applied in the GitHub UI, not in code.

## About section

- **Description:** Multilingual voice and text loan assistant for Indian users, in 10 languages. Flask, Llama 3.3 on Groq, Sarvam AI speech and translation, Telegram bot.
- **Website:** leave empty until the Vercel deployment works again (it currently returns an error), or link the demo video.
- **Topics:** `fintech` `multilingual` `indian-languages` `speech-to-text` `text-to-speech` `chatbot` `llm` `groq` `sarvam-ai` `flask` `telegram-bot` `loan-eligibility`

## Social preview

Upload `docs/assets/social-preview.png` (1280 x 640) under **Settings → General → Social preview**.

## Housekeeping

- Remove the committed `venv/`, `__pycache__/` and `telebot/` audio files from tracking. They are now in `.gitignore`, but ignoring doesn't untrack files that are already committed.
- Consider adding a license. This needs agreement from both contributors.
