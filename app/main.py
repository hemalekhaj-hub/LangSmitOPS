from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from app.config import settings
from app.graph import get_workflow
from app.schemas import ProductRequest, ProductResponse
from app.state import State
from app.ui import build_ui


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Compile the graph once at startup
    app.state.workflow = get_workflow()
    yield


app = FastAPI(
    title="Product Description Agent",
    description="LangGraph agent that generates product descriptions "
                "(parallel branches + quality improvement loop).",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/ui")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": settings.model_name,
        "api_key_configured": bool(settings.openrouter_api_key),
    }


@app.post("/generate", response_model=ProductResponse)
async def generate(request: ProductRequest):
    if not settings.openrouter_api_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is not configured.")

    initial_state: State = {
        "product_name": request.product_name,
        "basic_description": "",
        "features_benefits": "",
        "target_audience": "",
        "seo_keywords": "",
        "marketing_message": "",
        "final_description": "",
        "quality_score": 0,
        "improvement_count": 0,
    }

    try:
        result = await app.state.workflow.ainvoke(initial_state)
    except Exception as exc:  # surface upstream LLM errors clearly
        raise HTTPException(status_code=502, detail=f"Agent run failed: {exc}") from exc

    return result


# Gradio UI served at /ui on the same port as the API (/docs stays available)
app = gr.mount_gradio_app(app, build_ui(), path="/ui")
