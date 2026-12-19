from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent.graph import build_workflow
from app.agent.llm import MissingAPIKeyError
from app.main import app
from app.routers import product as product_router
from app.ui import generate_for_ui


class FakeLLM:
    """Deterministic fake LLM for testing graph and API flow offline."""

    def invoke(self, prompt):
        text = str(prompt)
        if "brief description" in text:
            return SimpleNamespace(content="A sleek insulated smart water bottle.")
        if "key features" in text:
            return SimpleNamespace(content="- Hydration reminders\n- Temperature display")
        if "target audience" in text:
            return SimpleNamespace(content="Fitness enthusiasts and busy commuters.")
        if "SEO keywords" in text:
            return SimpleNamespace(content="smart water bottle, hydration tracker, insulated bottle")
        if "marketing message" in text:
            return SimpleNamespace(content="Stay hydrated effortlessly with real-time tracking.")
        if "Polish and finalize" in text:
            return SimpleNamespace(content="Meet the Smart Water Bottle: effortless daily hydration.")
        if "Improve this product description" in text:
            return SimpleNamespace(content="Upgrade your hydration with the Smart Water Bottle.")
        return SimpleNamespace(content="Generated text")


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data


def test_generate_product_description_with_mock_workflow():
    fake_workflow = build_workflow(llm_provider=lambda: FakeLLM())
    client = TestClient(app)

    with (
        patch.object(product_router, "get_compiled_workflow", return_value=fake_workflow),
        patch("app.agent.nodes.random.randint", side_effect=[4, 7]),
    ):
        response = client.post(
            "/api/v1/product-description/generate",
            json={
                "product_name": "Smart Water Bottle",
                "quality_threshold": 6,
                "max_iterations": 5,
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["product_name"] == "Smart Water Bottle"
    assert body["quality_score"] == 7
    assert body["iterations"] == 2
    assert "Smart Water Bottle" in body["final_description"]
    assert body["features_benefits"]
    assert body["target_audience"]
    assert body["seo_keywords"]


def test_generate_returns_503_when_api_key_missing():
    def raise_missing_key():
        raise MissingAPIKeyError("OPENROUTER_API_KEY is not set.")

    workflow_without_key = build_workflow(llm_provider=raise_missing_key)
    client = TestClient(app)

    with patch.object(product_router, "get_compiled_workflow", return_value=workflow_without_key):
        response = client.post(
            "/api/v1/product-description/generate",
            json={"product_name": "Smart Water Bottle"},
        )

    assert response.status_code == 503
    assert "OPENROUTER_API_KEY" in response.json()["detail"]


def test_gradio_ui_mounted():
    client = TestClient(app)
    response = client.get("/ui/")
    assert response.status_code == 200
    assert "gradio" in response.text.lower()


def test_generate_for_ui_with_mock_workflow():
    fake_workflow = build_workflow(llm_provider=lambda: FakeLLM())

    with (
        patch.object(product_router, "get_compiled_workflow", return_value=fake_workflow),
        patch("app.agent.nodes.random.randint", side_effect=[5, 8]),
    ):
        (
            final_desc,
            score_text,
            iterations_text,
            basic_desc,
            features,
            audience,
            seo,
            marketing,
            status_msg,
        ) = generate_for_ui("Smart Water Bottle", 6, 5)

    assert "Smart Water Bottle" in final_desc
    assert score_text == "8 / 10"
    assert iterations_text == "2"
    assert basic_desc
    assert features
    assert audience
    assert seo
    assert marketing
    assert "Smart Water Bottle" in status_msg


def test_generate_for_ui_empty_product_name():
    final_desc, score_text, iterations_text, *_rest, status_msg = generate_for_ui("   ", 6, 5)
    assert final_desc == ""
    assert score_text == "—"
    assert iterations_text == "—"
    assert "enter a product name" in status_msg.lower()
