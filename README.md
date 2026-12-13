# Product Description Agent (FastAPI + LangGraph)

Generates a product description with a LangGraph workflow:

```
basic -> [features | audience | seo] (parallel) -> marketing -> final -> evaluate
                                                                          |
                                              score < threshold? -> improve -> evaluate (loop)
```

## Project layout

```
app/
  config.py    settings from env vars
  state.py     graph state
  llm.py       OpenRouter chat model
  nodes.py     node functions
  graph.py     workflow wiring
  schemas.py   request/response models
  main.py      FastAPI app
```

## Setup

```bash
cp .env.example .env      # then edit .env and add your keys
```

## Run locally (terminal)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Run with Docker Compose

```bash
docker compose up --build          # add -d to run in the background
docker compose logs -f             # view logs
docker compose down                # stop
```

## Try it

Interactive docs: http://localhost:8000/docs

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"product_name": "Smart Water Bottle"}'
```

Traces appear in LangSmith under the project set in `LANGSMITH_PROJECT`.
