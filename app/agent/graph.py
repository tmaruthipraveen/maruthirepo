from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from app.agent.llm import create_llm
from app.agent.nodes import build_nodes
from app.agent.state import ProductState
from app.config import get_settings


def _should_improve(state: ProductState) -> str:
    threshold = state.get("quality_threshold", 6)
    max_iterations = state.get("max_iterations", 5)
    if state["quality_score"] < threshold and state["iterations"] < max_iterations:
        return "improve"
    return "end"


def build_workflow(llm_provider: Callable[[], BaseChatModel] | None = None):
    """Compile the parallel + looping product description LangGraph workflow."""
    if llm_provider is None:
        llm_provider = lambda: create_llm(get_settings())

    nodes = build_nodes(llm_provider)
    workflow = StateGraph(ProductState)

    for name, node_fn in nodes.items():
        workflow.add_node(name, node_fn)

    workflow.add_edge(START, "basic")

    # Parallel fan-out
    workflow.add_edge("basic", "features")
    workflow.add_edge("basic", "audience")
    workflow.add_edge("basic", "seo")

    # Fan-in merge
    workflow.add_edge("features", "marketing")
    workflow.add_edge("audience", "marketing")
    workflow.add_edge("seo", "marketing")

    workflow.add_edge("marketing", "final")
    workflow.add_edge("final", "evaluate")

    # Quality check loop
    workflow.add_conditional_edges(
        "evaluate",
        _should_improve,
        {
            "improve": "improve",
            "end": END,
        },
    )
    workflow.add_edge("improve", "evaluate")

    return workflow.compile()
