from functools import lru_cache

from fastapi import APIRouter, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.agent.graph import build_workflow
from app.agent.llm import MissingAPIKeyError
from app.agent.state import ProductState
from app.config import get_settings
from app.schemas import ProductDescriptionRequest, ProductDescriptionResponse

router = APIRouter(
    prefix="/api/v1/product-description",
    tags=["Product Description Agent"],
)


@lru_cache
def get_compiled_workflow():
    """Lazily compile and cache the LangGraph workflow."""
    return build_workflow()


def build_initial_state(
    product_name: str,
    quality_threshold: int | None = None,
    max_iterations: int | None = None,
) -> ProductState:
    """Build the initial LangGraph state with configured defaults."""
    settings = get_settings()
    return {
        "product_name": product_name.strip(),
        "basic_description": "",
        "features_benefits": "",
        "target_audience": "",
        "seo_keywords": "",
        "marketing_message": "",
        "final_description": "",
        "quality_score": 0,
        "iterations": 0,
        "quality_threshold": (
            quality_threshold
            if quality_threshold is not None
            else settings.quality_threshold
        ),
        "max_iterations": (
            max_iterations
            if max_iterations is not None
            else settings.max_improve_iterations
        ),
    }


def to_response(result: dict) -> ProductDescriptionResponse:
    """Convert raw LangGraph output state to the API response model."""
    return ProductDescriptionResponse(
        product_name=result["product_name"],
        basic_description=result["basic_description"],
        features_benefits=result["features_benefits"],
        target_audience=result["target_audience"],
        seo_keywords=result["seo_keywords"],
        marketing_message=result["marketing_message"],
        final_description=result["final_description"],
        quality_score=result["quality_score"],
        iterations=result["iterations"],
    )


@router.post(
    "/generate",
    response_model=ProductDescriptionResponse,
    summary="Generate an optimized product description",
)
async def generate_product_description(
    payload: ProductDescriptionRequest,
) -> ProductDescriptionResponse:
    """Run the parallel + quality-loop LangGraph agent for a given product."""
    initial_state = build_initial_state(
        product_name=payload.product_name,
        quality_threshold=payload.quality_threshold,
        max_iterations=payload.max_iterations,
    )

    workflow = get_compiled_workflow()

    try:
        result = await run_in_threadpool(workflow.invoke, initial_state)
    except MissingAPIKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agent execution failed: {exc}",
        ) from exc

    return to_response(result)
