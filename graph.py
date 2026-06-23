from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command

from agent import parse_intent, generate_sql, validate_sql, assess_risk, request_approval, execute_query, \
    notify_rejected, format_result, route_after_validate_sql, router_after_assess_risk, router_after_request_approval, \
    debug_state
from models import State

graph_builder = StateGraph(State)
graph_builder.add_node("parse_intent", parse_intent)
graph_builder.add_node("generate_sql", generate_sql)
graph_builder.add_node("validate_sql", validate_sql)
graph_builder.add_node("assess_risk", assess_risk)
graph_builder.add_node("request_approval", request_approval)
graph_builder.add_node("execute_query", execute_query)
graph_builder.add_node("notify_rejected", notify_rejected)
graph_builder.add_node("format_result", format_result)

graph_builder.add_edge(START, "parse_intent")
graph_builder.add_edge("parse_intent", "generate_sql")
graph_builder.add_edge("generate_sql", "validate_sql")
graph_builder.add_conditional_edges(
    "validate_sql",
    route_after_validate_sql
)

graph_builder.add_conditional_edges(
    "assess_risk",
    router_after_assess_risk
)

graph_builder.add_conditional_edges("request_approval", router_after_request_approval)
graph_builder.add_edge("execute_query", "format_result")
graph_builder.add_edge("format_result", END)
graph_builder.add_edge("notify_rejected", END)
memory = MemorySaver()

graph = graph_builder.compile(
    checkpointer=memory
)


def run_agent():
    try:
        context_messages = []

        config = {
            "configurable": {
                "thread_id": "user_1"
            }
        }

        while True:
            user_question = input("\nEnter question: ").strip()

            if user_question.lower() == "exit":
                print("Bye 👋")
                break

            state = State(
                question=user_question,
                context_messages=context_messages
            )

            result = graph.invoke(
                state,
                config=config
            )

            if "__interrupt__" in result:
                print("\n⚠️ Approval required")
                print(result["__interrupt__"])

                answer = input("Grant access? (yes/no): ")
                approved = answer.lower() == "yes"

                result = graph.invoke(
                    Command(resume=approved),
                    config=config
                )

            print("\nGRAPH RESULT")

            debug_state(State(**result))

            context_messages.append(
                HumanMessage(content=user_question)
            )

            if result.get("generate_sql"):
                context_messages.append(
                    AIMessage(content=result["generate_sql"].sql)
                )

            MAX_MESSAGES = 20
            REMOVE_MESSAGES = 6

            if len(context_messages) >= MAX_MESSAGES:
                print(f"\n⚠️ Context limit reached. Removing pairs...")
                del context_messages[:REMOVE_MESSAGES]

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    run_agent()