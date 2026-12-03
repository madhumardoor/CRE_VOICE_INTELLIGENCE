# CRE Voice Intelligence — Phase 1 (Foundation)

Independent backend for a multilingual commercial-real-estate voice platform.
**Phase 1 scope only:** FastAPI + PostgreSQL + SQLAlchemy + Alembic, organizations, contacts,
properties/units, inventory (with history + verification), requirements, synthetic data, tests.
No voice, LLM, telephony, CRM or real customer data exists yet.

## What is implemented
| Area | Status |
|---|---|
| Organizations, contacts, properties, units, inventory, requirements (CRUD, filters, pagination) | Done |
| Category-specific property attributes (configurable registry) | Done |
| Inventory: unverified by default, edits revoke verification, append-only history | Done |
| Monthly vs annual rent, currency, area-unit enforced at the API | Done |
| Static API-key auth (`X-API-Key`), fails closed | Done (role-based access is later) |
| Synthetic data (14 contacts, 12 properties across all 10 categories, 9 inventory, 8 requirements) | Done |
| Alembic migration, DB verification script, 45 automated tests | Done |
| Calls, transcripts, consent, suppression, language tables, agents, voice, dashboard | **Not started** (Phases 2–8) |

## Setup (Windows CMD)
Prerequisites: Python 3.11+ and PostgreSQL 15/16 installed (psql on PATH).

```cmd
cd CRE_VOICE_INTELLIGENCE\backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

psql -U postgres -c "CREATE USER cre WITH PASSWORD 'choose_a_password' CREATEDB;"
psql -U postgres -c "CREATE DATABASE cre_voice OWNER cre;"
psql -U postgres -c "CREATE DATABASE cre_voice_test OWNER cre;"

copy .env.example .env
```
Edit `.env`: set the password in `DATABASE_URL` / `TEST_DATABASE_URL` and choose your own `API_KEYS`.

```cmd
alembic upgrade head
python -m scripts.seed_synthetic
python -m scripts.verify_db
uvicorn app.main:app --reload
```
Open http://localhost:8000/docs (click *Authorize* and paste your API key).

## Tests
```cmd
python -m pytest -q
```
Uses `TEST_DATABASE_URL` (PostgreSQL) if set, otherwise in-memory SQLite.

## API (all under `/api/v1`, header `X-API-Key`; `GET /health` is public)
`organizations`, `contacts`, `properties` (+ `/{id}/units`), `inventory` (+ `/{id}/verify`, `/{id}/history`),
`requirements` — each with POST / GET list / GET by id / PUT. List endpoints take `limit`, `offset` and filters.
Not in Phase 1 (the master prompt lists them for later phases): conversations, calls, opportunities, notifications, simulation.

## Design notes
- UUID keys, `TIMESTAMPTZ`, JSONB for flexible attributes; enums stored as VARCHAR+CHECK so new values need no `ALTER TYPE`.
- Original units/currencies are stored as given; nothing is converted.
- Seed phone numbers (`+910…`) cannot be real Indian numbers and emails use `.invalid`. Do not use them for dialling.
- `.env` is git-ignored. Never commit secrets or customer data.

## Common errors
| Error | Fix |
|---|---|
| `password authentication failed` | Password in `.env` must match the `CREATE USER` password |
| `relation "organizations" does not exist` | Run `alembic upgrade head` |
| `401 Invalid or missing API key` | Send `X-API-Key` matching a value in `API_KEYS` |
| `409 Integrity error` | Duplicate phone number or unit label |
| `422` on inventory/requirement | Rent/budget needs currency, period (month/year) and basis (total/per_area); areas need a unit |
| `psql` not recognised | Add PostgreSQL's `bin` folder to PATH |
