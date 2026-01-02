from typing import Annotated, List
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict
from pydantic import BaseModel


# --- 1. STATE DEFINITION ---
class AgentState(TypedDict):
    # Use add_messages so new messages are appended, not overwritten
    messages: Annotated[List[BaseMessage], add_messages]
    research_required: bool
    research_data: str
    report: str
    next_step: str

    "add messages update the state automatically and not rewrite the whole list"
