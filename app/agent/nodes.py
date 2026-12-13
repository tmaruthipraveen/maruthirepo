import random
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.state import ProductState


def _extract_text(content: object) -> str:
    """Normalize LangChain message content into a string."""
    if isinstance(content, str):
        return content
    return str(content)


def build_nodes(get_llm: Callable[[], BaseChatModel]) -> dict[str, Callable[[ProductState], dict]]:
    """Create LangGraph node callables bound to the provided LLM provider."""

    def generate_basic_description(state: ProductState) -> dict:
        llm = get_llm()
        response = llm.invoke([
            SystemMessage(content="You generate short product descriptions."),
            HumanMessage(content=f"Write a brief description of '{state['product_name']}'."),
        ])
        return {"basic_description": _extract_text(response.content)}

    def add_features(state: ProductState) -> dict:
        llm = get_llm()
        response = llm.invoke(
            f"List key features and benefits:\n{state['basic_description']}"
        )
        return {"features_benefits": _extract_text(response.content)}

    def identify_audience(state: ProductState) -> dict:
        llm = get_llm()
        response = llm.invoke(
            f"Who is the ideal target audience for this product?\n{state['basic_description']}"
        )
        return {"target_audience": _extract_text(response.content)}

    def generate_seo_keywords(state: ProductState) -> dict:
        llm = get_llm()
        response = llm.invoke(
            f"Generate SEO keywords for this product:\n{state['basic_description']}"
        )
        return {"seo_keywords": _extract_text(response.content)}

    def create_marketing_message(state: ProductState) -> dict:
        llm = get_llm()
        combined = (
            f"Features:\n{state['features_benefits']}\n\n"
            f"Audience:\n{state['target_audience']}\n\n"
            f"SEO:\n{state['seo_keywords']}\n"
        )
        response = llm.invoke(
            f"Create a compelling marketing message using:\n{combined}"
        )
        return {"marketing_message": _extract_text(response.content)}

    def polish_final_description(state: ProductState) -> dict:
        llm = get_llm()
        response = llm.invoke(
            f"Polish and finalize:\n{state['marketing_message']}"
        )
        return {"final_description": _extract_text(response.content)}

    def evaluate_quality(state: ProductState) -> dict:
        """Simulated quality scoring; replace with an LLM-as-a-judge call if needed."""
        score = random.randint(3, 7)
        return {
            "quality_score": score,
            "iterations": state.get("iterations", 0) + 1,
        }

    def improve_description(state: ProductState) -> dict:
        llm = get_llm()
        response = llm.invoke(
            f"Improve this product description to make it more persuasive:\n{state['final_description']}"
        )
        return {"final_description": _extract_text(response.content)}

    return {
        "basic": generate_basic_description,
        "features": add_features,
        "audience": identify_audience,
        "seo": generate_seo_keywords,
        "marketing": create_marketing_message,
        "final": polish_final_description,
        "evaluate": evaluate_quality,
        "improve": improve_description,
    }
