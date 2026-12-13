"""LangGraph wiring for the two-stage (massing -> details) agent.

    START -> massing_planner -> renderer -> massing_critic --(revise)--> renderer
                                                 \\--(stage done)--> roof_search -> detail_planner
                                                                     -> feature_search -> renderer
                                renderer -> detail_critic --(revise)--> renderer
                                                 \\--(done)--> approval --(yes)--> exporter -> END
                                                                       \\--(no)--> END

One renderer node serves both stages; the state's `stage` field decides whether it
renders massing only and which critic runs next. The approval node uses
LangGraph's interrupt(): the run pauses before the state-changing export tool.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, TypedDict

from .llm import StructuredLLM
from .nodes import (
    AgentSettings,
    make_nodes,
    route_after_detail_critic,
    route_after_massing_critic,
    route_after_render,
)
from .tools import McpTools


class BuildState(TypedDict, total=False):
    prompt: str
    target_images: dict[str, str]
    export_name: str
    stage: str
    spec: dict
    iteration: int
    history: Annotated[list[dict], operator.add]
    notes: Annotated[list[str], operator.add]
    target_windows: dict
    target_outline: dict
    best_massing: dict
    best: dict
    repairs: int
    fallbacks: int
    overrules: int
    search_renders: int
    search_changes: int
    verified_features: str
    massing_stop_reason: str
    done: bool
    stop_reason: str
    approved: bool
    export_result: dict


def build_graph(
    llm: StructuredLLM,
    tools: McpTools,
    settings: AgentSettings | None = None,
    require_approval: bool = True,
    checkpointer=None,
):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    settings = settings or AgentSettings()
    ask: Callable[[dict], Any] | None = interrupt if require_approval else None
    nodes = make_nodes(llm, tools, settings, ask)

    g = StateGraph(BuildState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "massing_planner")
    g.add_edge("massing_planner", "renderer")
    g.add_conditional_edges("renderer", route_after_render, ["massing_critic", "detail_critic"])
    g.add_conditional_edges("massing_critic", route_after_massing_critic, ["roof_search", "renderer"])
    g.add_edge("roof_search", "detail_planner")
    g.add_edge("detail_planner", "feature_search")
    g.add_edge("feature_search", "renderer")
    g.add_conditional_edges("detail_critic", route_after_detail_critic, ["approval", "renderer"])
    g.add_conditional_edges("approval", lambda s: "exporter" if s.get("approved") else END, ["exporter", END])
    g.add_edge("exporter", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


async def run_session(graph, inputs: dict, thread_id: str, on_interrupt: Callable[[dict], Any]) -> dict:
    """Run the graph to completion, answering any interrupt with on_interrupt(payload)."""
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
    result = await graph.ainvoke(inputs, config)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        result = await graph.ainvoke(Command(resume=on_interrupt(payload)), config)
    return result
