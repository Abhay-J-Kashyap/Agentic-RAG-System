from typing import List

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    """Structured output of the query-rewriting node."""

    is_clear: bool = Field(
        description="True if the user's question is clear enough to research."
    )
    questions: List[str] = Field(
        default_factory=list,
        description="One to three rewritten, self-contained retrieval queries.",
    )
    clarification_needed: str = Field(
        default="",
        description="If is_clear is False, what the user needs to specify.",
    )
