# Bubble & Dish AI Assistant

An isolated, WhatsApp-style conversational agent for **Bubble & Dish**, a
boutique, cage free grooming studio, daycare and stay space for dogs and cats at
Shop No. 18, Ground Floor, Juhu Tara Road, Juhu, Santacruz West, Mumbai,
Maharashtra, India.

This is a **prototype demonstration**. It is not connected to the brand's live
WhatsApp, booking, payment or studio systems, and it cannot confirm prices,
appointment availability, bookings or payments.

## What it does

- Holds a natural, conversation-first chat with real conversation history.
- Answers general pet care and grooming questions separately from verified
  business facts.
- Keeps replies short (normally 2-5 sentences, one follow-up question).
- Uses an in-memory conversation store only: no customer data is written to disk.
- Runs in deterministic mock mode until **Bubble & Dish-specific** Groq values
  are configured.
- Shows provenance for every business fact in `data/knowledge/`.

## Business facts

All business-specific claims come from `data/knowledge/business.json`, with
source URLs and access dates in `data/knowledge/sources.json` and
`data/knowledge/evidence_ledger.json`. The website was reviewed on 2026-12-12.

Key details:

- Studio: Shop No. 18, Ground Floor, Juhu Tara Road, Opp. Ajivasan Hall, Near
  PVR Lido Cinema, Juhu, Santacruz West, Mumbai 400049
- Phone / WhatsApp: +91 93724 77853
- Email: bubbleanddish@gmail.com
- Website: https://bubbleanddish.in
- WhatsApp: https://wa.me/919372477853
- Instagram: https://instagram.com/bubbleanddish.in
- Hours: open daily, 10:00 AM to 9:00 PM (website listing; confirm the exact
  appointment slot before visiting)
- Founders: Kunal Sarin and Akshaya Satyanarayan; the business is named after
  their two dogs, Bubble and Dish
- Services: dog and cat grooming, Club B&D daycare, The Bubble Suite overnight
  boarding and The Mezzanine event space
- Grooming: appointment only, cage free, a complimentary consultation and coat
  assessment first, using Bio-Groom, Forbis and Hydra products
- Daycare: drop off 9-10 AM and pick up 5-7 PM, pre registration, a
  complimentary 2 hour trial, small groups and WhatsApp updates at 11 AM and
  3 PM
- Boarding: The Bubble Suite, limited to 3 pets a night, 48 hours' notice
  (7 days over Diwali, Christmas and New Year), current DHPP, Rabies and
  Bordetella vaccinations, and a prior daycare trial
- The Mezzanine: private 400 sq ft hire for about 5 or 6 pets, slots from
  2 hours to a full day, 72 hours' notice; Pawflix Movie Night is monthly and
  limited to 8 dogs
- Pricing: **no fixed prices are published**; pricing is confirmed at booking
  based on breed, coat type, condition and temperament
- Payment and cancellation: the reviewed pages do not list payment methods,
  deposits or a separate cancellation and refund policy, so those details are
  confirmed directly with Bubble & Dish

The assistant must not invent any price, discount, offer, availability,
vaccination rule or policy, and must tell the customer that Bubble & Dish
confirms final pricing and availability directly.

## Safety rules

- No invented prices, discounts, offers, appointment availability, inclusions,
  policies, contact details, booking statuses or callbacks.
- A customer's own budget, dates and area are treated as enquiry context, never
  as a business price or confirmation.
- If no currency is stated, the assistant asks which currency instead of
  assuming one.
- No veterinary, medical or medication advice; health concerns are referred to
  a qualified veterinarian.
- No false handoff: the assistant cannot forward an enquiry to a person.
- Provider errors are reported honestly; mock text is never substituted for a
  failed live AI response.
- Hours are quoted with a caveat and never presented as live status.

## Project layout

```
bubble-and-dish-agent/
  main.py                       FastAPI app, health check, static hosting
  app/
    API/chat.py                 HTTP and WebSocket chat endpoints
    API/whatsapp.py             Disabled WhatsApp integration stub
    Core/config.py              Settings and environment handling
    Core/memory_store.py        Bounded in-memory conversation store
    Models/business.py          Provenance-labelled knowledge models
    Services/ai_provider.py     Mock and optional Groq providers, guardrails
    Services/conversation_engine.py  Intent, context and reply orchestration
    Services/knowledge.py       Knowledge loaders
  data/knowledge/               Business facts, sources and evidence ledger
  static/                       Chat interface
  Tests/                        Unit and integration tests
  render.yaml                   Render Blueprint (autoDeploy: false)
```

## Run locally

```powershell
cd bubble-and-dish-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8021
```

`.env` keeps `AI_PROVIDER_MODE=auto`, so the Groq key is used whenever it is
present. To force deterministic offline replies for a demo, set
`$env:AI_PROVIDER_MODE = "mock"` in that terminal before starting the app.

Open http://127.0.0.1:8021. Localhost is only for development; deployment targets
Render directly.

### Check whether the AI is actually connected

- The chat header shows **AI connected** when Groq is active, or
  **Mock demo mode - AI not connected** when it is not.
- `GET /health` reports `ai_provider_mode`, `provider_status` and
  `groq_configured`.
- If you see mock mode in a deployment, the server is missing `GROQ_API_KEY` or
  `GROQ_MODEL`. Add them in the Render dashboard and redeploy. The app never
  pretends mock replies are AI output.

## Run the tests

```powershell
python -m pytest -q
```

Tests never call a real AI provider and never spend API credits.

## Provider configuration

The default `AI_PROVIDER_MODE=auto` uses Groq only when **both** `GROQ_API_KEY`
and `GROQ_MODEL` are set; otherwise it stays in deterministic mock mode.

The demo Groq key is stored in the local gitignored `.env` (and in the Render
dashboard), never in the repository. For a real client, use a separate API key.
Tests always force mock mode, so they never spend API credits.

## Render deployment

See `DEPLOY_RENDER.md`. The blueprint sets `autoDeploy: false`, so no release
happens without an explicit human action.

## Limitations

- No live WhatsApp connection.
- No booking, payment or provider API access.
- No persistent customer storage.
- Website content can change at any time and is not a live quote.
