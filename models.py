from langchain_core.messages import BaseMessage
from pydantic import BaseModel
from typing import Optional, Literal

class ParseIntent(BaseModel):
    question: str
    intent_type: Literal["aggregation", "filter", "detail", "modification"]
    is_follow_up: bool
    entities: list[Literal["users", "transactions", "merchants", "credit_applications"]]
    metrics: list[Literal["count", "sum", "avg", "none"]] = []
    group_by: list[str] = []
    filters: dict = {"is_test": None}
    time_range: Optional[str] = None
    limit: Optional[int] = None


class Generate_Sql(BaseModel):
    sql: str


class State(BaseModel):
    question: str
    parse_intent: Optional[ParseIntent] = None
    generate_sql: Optional[Generate_Sql] = None
    context_messages: list[BaseMessage] = []
    is_valid: Optional[bool] = None
    risk_level: Optional[Literal["low", "medium", "high"]] = None
    approval: Optional[bool] = None
    sql_result: Optional[list[dict]] = None
    final_answer: Optional[str] = None
    notification: Optional[str] = None