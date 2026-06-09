from langgraph.graph import END, START, StateGraph

from app.agent.nodes.classify import classify_query
from app.agent.nodes.generate import generate_answer
from app.agent.state import AgentState


def build_agent_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("classify_query", classify_query)
    workflow.add_node("generate_answer", generate_answer)

    workflow.add_edge(START, "classify_query")
    workflow.add_edge("classify_query", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()