"""Builds the LangGraph workflow: parallel fan-out/fan-in, then a quality loop."""
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.nodes import (
    add_features,
    create_marketing_message,
    evaluate_quality,
    generate_basic_description,
    generate_seo_keywords,
    identify_audience,
    improve_description,
    polish_final_description,
)
from app.state import State


def route_after_evaluation(state: State) -> str:
    needs_work = state["quality_score"] < settings.quality_threshold
    can_retry = state["improvement_count"] < settings.max_improvements
    return "improve" if needs_work and can_retry else "end"


def build_workflow():
    workflow = StateGraph(State)

    workflow.add_node("basic", generate_basic_description)
    workflow.add_node("features", add_features)
    workflow.add_node("audience", identify_audience)
    workflow.add_node("seo", generate_seo_keywords)
    workflow.add_node("marketing", create_marketing_message)
    workflow.add_node("final", polish_final_description)
    workflow.add_node("evaluate", evaluate_quality)
    workflow.add_node("improve", improve_description)

    workflow.add_edge(START, "basic")

    # Parallel fan-out
    workflow.add_edge("basic", "features")
    workflow.add_edge("basic", "audience")
    workflow.add_edge("basic", "seo")

    # Fan-in: marketing waits for all three branches
    workflow.add_edge(["features", "audience", "seo"], "marketing")
    workflow.add_edge("marketing", "final")

    # Quality loop
    workflow.add_edge("final", "evaluate")
    workflow.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {"improve": "improve", "end": END},
    )
    workflow.add_edge("improve", "evaluate")

    return workflow.compile()


@lru_cache(maxsize=1)
def get_workflow():
    """Compile the graph once and share it between the API and the UI."""
    return build_workflow()
