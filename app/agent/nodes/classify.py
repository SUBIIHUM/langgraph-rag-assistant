from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agent.state import AgentState
from app.llm.client import llm


class RouteDecision(BaseModel):
    route: Literal["document", "general"] = Field(
        description=(
            "Use 'document' when the question should be answered "
            "from indexed documents. Use 'general' for ordinary "
            "knowledge questions that do not depend on documents."
        )
    )
    reason: str = Field(
        description="A short explanation for the selected route."
    )


ROUTER_SYSTEM_PROMPT = """
You route user questions for a RAG assistant.

Choose exactly one route:

- document:
  The user asks about uploaded files, PDFs, reports, policies,
  dissertations, document contents, or information that may need
  retrieval from the indexed document collection.

- general:
  The user asks a general knowledge question that can be answered
  without searching indexed documents.

Important:
1. A question may require document retrieval even if it does not
   explicitly contain words such as PDF, file, or document.
2. Questions about a dissertation, research results, project details,
   internal policy, or uploaded material should use document.
3. Do not answer the question. Only classify it.
""".strip()


structured_router = llm.with_structured_output(RouteDecision)


async def classify_query(
    state: AgentState,
) -> dict[str, Any]:
    try:
        decision = await structured_router.ainvoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=state["query"]),
            ]
        )

        return {
            "route": decision.route,
            "route_reason": decision.reason,
        }

    except Exception as exc:
        # Safe fallback: try retrieval rather than accidentally
        # bypassing indexed documents.
        return {
            "route": "document",
            "route_reason": (
                "Structured routing failed; document retrieval "
                f"was selected as a safe fallback. Error: {exc}"
            ),
        }


def route_query(
    state: AgentState,
) -> Literal[
    "retrieve_documents",
    "generate_general_answer",
]:
    if state["route"] == "document":
        return "retrieve_documents"

    return "generate_general_answer"