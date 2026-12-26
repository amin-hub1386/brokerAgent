# Kalayab (MVP)

Persian AI brokerage bot for Bale messenger. Current stage: **Stage 4 — SQLite profiles and persistent memory**.

## Requirements

- Python 3.12
- A Bale bot token from [@botfather](https://ble.ir/botfather) in Bale
- An OpenRouter API key and a model ID (for example `openai/gpt-4o-mini`)

## Setup

```powershell
cd C:\Users\Asus\kalayab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set BALE_BOT_TOKEN, OPENROUTER_API_KEY and OPENROUTER_MODEL
```

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

The bot calls `getMe`, opens the SQLite database (`data/kalayab.db` by
default), then long-polls `getUpdates` against
`https://tapi.bale.ai/bot<token>/<method>` (official Bale Bot API). Every
incoming user profile and conversation turn is stored per Bale user ID, so
context survives restarts.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Structure

```
kalayab/
├── main.py                  # entry point: config, logging, polling
├── app/
│   ├── config.py            # environment loading and validation
│   ├── logging_config.py    # logging setup (hides HTTP URLs / token)
│   ├── bot/
│   │   ├── client.py        # Bale Bot API client (getMe/getUpdates/sendMessage)
│   │   ├── polling.py       # long polling + concurrent update dispatch
│   │   └── handlers.py      # update → profile + reply handling
│   ├── agent/
│   │   ├── core.py          # OpenRouter client + per-user ConversationAgent
│   │   └── prompts.py       # Persian system prompt and guardrails
│   ├── database/
│   │   ├── db.py            # async SQLite wrapper + schema
│   │   ├── users.py         # user profile repository
│   │   └── history.py       # persistent per-user conversation history
├── data/                    # local SQLite files (git-ignored)
└── tests/
```
