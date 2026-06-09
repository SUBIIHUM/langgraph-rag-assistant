from langgraph.graph import END, START, StateGraph

from app.agent.nodes.classify import classify_query, route_query
from app.agent.nodes.generate import (
    generate_general_answer,
    generate_rag_answer,
)
from app.agent.nodes.retrieve import retrieve_documents
from app.agent.state import AgentState


def build_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("classify_query", classify_query)
    workflow.add_node("retrieve_documents", retrieve_documents)
    workflow.add_node(
        "generate_general_answer",
        generate_general_answer,
    )
    workflow.add_node(
        "generate_rag_answer",
        generate_rag_answer,
    )

    workflow.add_edge(START, "classify_query")

    workflow.add_conditional_edges(
        "classify_query",
        route_query,
        {
            "retrieve_documents": "retrieve_documents",
            "generate_general_answer": "generate_general_answer",
        },
    )

    workflow.add_edge(
        "retrieve_documents",
        "generate_rag_answer",
    )

    workflow.add_edge(
        "generate_general_answer",
        END,
    )

    workflow.add_edge(
        "generate_rag_answer",
        END,
    )

    return workflow.compile()
