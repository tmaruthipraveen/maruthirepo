from pydantic import BaseModel, Field


class ProductDescriptionRequest(BaseModel):
    product_name: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Name of the product to generate a description for.",
        examples=["Smart Water Bottle"],
    )
    quality_threshold: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Minimum quality score required before stopping improvement loop (defaults to QUALITY_THRESHOLD setting, 6).",
    )
    max_iterations: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Maximum number of quality evaluation iterations (defaults to MAX_IMPROVE_ITERATIONS setting, 5).",
    )


class ProductDescriptionResponse(BaseModel):
    product_name: str
    basic_description: str
    features_benefits: str
    target_audience: str
    seo_keywords: str
    marketing_message: str
    final_description: str
    quality_score: int
    iterations: int


class HealthResponse(BaseModel):
    status: str
    openrouter_configured: bool
    langsmith_tracing: bool
    model: str
