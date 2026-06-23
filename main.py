from fastapi import FastAPI
from pydantic import BaseModel

from langgraph.types import Command

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from graph import graph
from models import State

app = FastAPI()

sessions = {}


class ChatRequest(BaseModel):
    session_id: str
    question: str


class ApprovalRequest(BaseModel):
    session_id: str
    approved: bool

@app.post("/chat")
def chat(request: ChatRequest):

    if request.session_id not in sessions:
        sessions[request.session_id] = {
            "context_messages": []
        }

    context_messages = sessions[
        request.session_id
    ]["context_messages"]

    state = State(
        question=request.question,
        context_messages=context_messages
    )

    config = {
        "configurable": {
            "thread_id": request.session_id
        }
    }

    result = graph.invoke(
        state,
        config=config
    )

    if "__interrupt__" in result:
        return {
            "status": "approval_required",
            "approval_request": result["__interrupt__"]
        }

    context_messages.append(
        HumanMessage(content=request.question)
    )

    if result.get("generate_sql"):
        context_messages.append(
            AIMessage(
                content=result["generate_sql"].sql
            )
        )

    MAX_MESSAGES = 20
    REMOVE_MESSAGES = 6

    if len(context_messages) >= MAX_MESSAGES:
        del context_messages[:REMOVE_MESSAGES]

    return {
        "status": "completed",
        "result": result
    }

@app.post("/request_approval")
def request_approval(
    request: ApprovalRequest
):

    config = {
        "configurable": {
            "thread_id": request.session_id
        }
    }

    result = graph.invoke(
        Command(
            resume=request.approved
        ),
        config=config
    )

    return {
        "status": "completed",
        "result": result
    }