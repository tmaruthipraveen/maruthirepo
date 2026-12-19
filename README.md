# Product Description Agent (FastAPI + LangGraph)

Modular FastAPI service converted from a LangGraph + LangSmith notebook with parallel fan-out/fan-in and a quality-check improvement loop.

## Project Structure

```
product-description-agent/
├── app/
│   ├── main.py              # FastAPI entrypoint, /health & mounted Gradio /ui
│   ├── ui.py                # Gradio web interface (mounted at /ui or standalone)
│   ├── config.py            # Environment settings & LangSmith setup
│   ├── schemas.py           # Request/Response Pydantic models
│   ├── routers/
│   │   └── product.py       # POST /api/v1/product-description/generate
│   └── agent/
│       ├── state.py         # LangGraph ProductState
│       ├── llm.py           # OpenRouter ChatOpenAI factory
│       ├── nodes.py         # Basic, parallel, merge, polish, evaluate, improve
│       └── graph.py         # StateGraph wiring
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Run Locally (Terminal)

```bash
cd /Users/prkasave/.gemini/antigravity/scratch/product-description-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Add your OpenRouter key (and optional LangSmith key) to `.env`:

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
```

Start the server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open:
- **Gradio UI:** `http://localhost:8000/ui`
- **Swagger UI:** `http://localhost:8000/docs`

Or run the Gradio UI standalone on port `7860`:

```bash
python -m app.ui
```

Or test the API via `curl`:

```bash
curl -X POST http://localhost:8000/api/v1/product-description/generate \
  -H "Content-Type: application/json" \
  -d '{"product_name": "Smart Water Bottle"}'
```

## Run with Docker Compose

```bash
docker compose up --build
```
