import gradio as gr
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.agent.llm import is_openrouter_configured
from app.config import get_settings
from app.routers.product import router as product_router
from app.schemas import HealthResponse
from app.ui import GRADIO_CSS, GRADIO_THEME, build_gradio_app

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "FastAPI service wrapping a parallel and quality-looping LangGraph agent "
        "for generating product descriptions with optional LangSmith tracing."
    ),
)

app.include_router(product_router)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health() -> HealthResponse:
    current = get_settings()
    return HealthResponse(
        status="ok",
        openrouter_configured=is_openrouter_configured(current.openrouter_api_key),
        langsmith_tracing=bool(current.langsmith_tracing and current.langsmith_api_key),
        model=current.llm_model,
    )


app = gr.mount_gradio_app(
    app,
    build_gradio_app(),
    path="/ui",
    theme=GRADIO_THEME,
    css=GRADIO_CSS,
)
