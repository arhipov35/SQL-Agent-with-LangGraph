import json
import os
import random
import time

from pathlib import Path
import psycopg2
from jinja2 import Environment, FileSystemLoader
from langchain_core.messages import HumanMessage

from langgraph.types import interrupt
from pydantic import ValidationError
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from logs import success, error
from models import State, ParseIntent, Generate_Sql

load_dotenv()

MODEL_NAME = "gemini-2.5-flash"
api_key = os.getenv("GEMINI_API_KEY")
BASE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = BASE_DIR / "prompts"

DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")

jinja_env = Environment(
    loader=FileSystemLoader(PROMPTS_DIR),
)


def create_llm(temperature):
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in .env"
        )

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=temperature,
        response_mime_type="application/json"
    )


def render_prompt(template_name: str, **kwargs) -> str:
    prompt_path = PROMPTS_DIR / template_name

    if prompt_path.exists():
        success(f"Prompt template found: {template_name}")
    else:
        error(f"Prompt template not found: {template_name}")
        raise FileNotFoundError(f"Prompt path template not found: {prompt_path}")

    template = jinja_env.get_template(template_name)
    rendered = template.render(**kwargs).strip()

    success(f"Prompt collected: {template_name}")
    return rendered


def parse_intent(state: State, max_retries: int = 3):
    llm = create_llm(temperature=0)
    history = "\n".join(
        [
            f"{msg.type}: {msg.content}"
            for msg in state.context_messages
        ]
    )
    prompt = render_prompt("intent_parser.j2", history=history, question=state.question)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": prompt
            },
        ]
    )
    attempt = 0

    while attempt < max_retries:
        try:
            response = llm.invoke([message])

            content = response.content.strip()

            if not content:
                raise ValueError("Gemini returned an empty response.")

            parse_intent = ParseIntent.model_validate_json(content)

            success("ParseIntent completed")

            return {"parse_intent": parse_intent}

        except (Exception, ValidationError) as e:
            attempt += 1

            if attempt >= max_retries:
                raise RuntimeError(
                    f"ParseIntent failed after {max_retries} attempts: {e}"
                )

            sleep_time = (2 ** attempt) + random.uniform(0, 1)

            error(
                f"ParseIntent failed (attempt {attempt}), retry in {sleep_time:.2f}s: {e}"
            )

            time.sleep(sleep_time)


def generate_sql(state: State, max_retries: int = 3):
    llm = create_llm(temperature=0)

    schema = """
        Tables:
        users:
        - id
        - created_at
        - channel
        - is_test

        merchants:
        - id
        - name
        - is_test

        transactions:
        - id
        - user_id
        - merchant_id
        - amount
        - created_at

        credit_applications:
        - id
        - user_id
        - status
        - processing_time_seconds
        - created_at
        """
    prompt = render_prompt("sql_generator.j2", schema=schema, intent=state.parse_intent.model_dump_json(indent=2))

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": prompt
            },
        ]
    )
    attempt = 0

    while attempt < max_retries:
        try:
            response = llm.invoke([message])

            content = response.content.strip().strip('"')

            if not content:
                raise ValueError("Gemini returned an empty response.")

            generate_sql = Generate_Sql(sql=content)

            success("Generate_sql completed")

            return {"generate_sql": generate_sql}

        except (Exception, ValidationError) as e:
            attempt += 1

            if attempt >= max_retries:
                raise RuntimeError(
                    f"Generate_sql failed after {max_retries} attempts: {e}"
                )

            sleep_time = (2 ** attempt) + random.uniform(0, 1)

            error(
                f"Generate_sql failed (attempt {attempt}), retry in {sleep_time:.2f}s: {e}"
            )

            time.sleep(sleep_time)


def validate_sql(state: State):
    llm = create_llm(temperature=0)
    prompt = render_prompt("sql_validator.j2", sql=state.generate_sql.sql)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": prompt
            },
        ]
    )
    try:
        response = llm.invoke([message])

        is_valid = response.content.strip().lower()

        if is_valid == "true":
            print("The sql is valid")
        else:
            print("The sql is not valid.")

        return {"is_valid": is_valid}

    except Exception as e:
        print(f"Validate_sql error: {e}")
        return {"is_valid": False}


def route_after_validate_sql(state: State):
    if state.is_valid:
        return "assess_risk"
    return "notify_rejected"


def assess_risk(state: State):
    llm = create_llm(temperature=0)
    prompt = render_prompt("risk_classifier.j2", sql=state.generate_sql.sql)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": prompt
            }
        ]
    )
    try:
        response = llm.invoke([message])
        risk_level = response.content.strip().lower().replace('"', '').strip()

        if risk_level in ["low", "medium", "high"]:
            print(f"Risk classified: {risk_level}")
        else:
            print("Invalid risk output, defaulting to high")
            print(risk_level)
            risk_level = "high"

        return {"risk_level": risk_level}

    except Exception as e:
        print(f"Assess_risk error: {e}")
        return {"risk_level": "high"}


def router_after_assess_risk(state: State):
    if state.risk_level == "high":
        return "request_approval"
    return "execute_query"


def request_approval(state: State):
    print("NODE: request_approval")
    approval = interrupt(
        {
            "message": "Confirmation required",
            "sql": state.generate_sql.sql,
            "risk_level": state.risk_level
        }
    )
    return {"approval": approval}


def router_after_request_approval(state: State):
    if state.approval:
        return "execute_query"
    return "notify_rejected"


def notify_rejected(state: State):
    print("NODE: notify_rejected")

    if state.approval is False:
        reason = "Request rejected by engineer"

    elif state.is_valid is False:
        reason = "SQL validation failed"

    else:
        reason = "Request rejected"

    print("\nNotification:")
    print(reason)
    return {
        "notification": reason
    }


def execute_query(state: State):
    print("NODE: execute_query")
    DEFAULT_LIMIT = 100
    sql = state.generate_sql.sql.strip()
    if sql.upper().startswith("SELECT"):
        if "LIMIT" not in sql.upper():
            sql = f"{sql.rstrip(';')} LIMIT {DEFAULT_LIMIT}"
    conn = None
    cursor = None
    try:
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT
        )

        conn.set_session(readonly=True)

        cursor = conn.cursor()

        cursor.execute(sql)

        if cursor.description:

            columns = [
                desc[0]
                for desc in cursor.description
            ]

            rows = cursor.fetchall()

            sql_result = [
                dict(zip(columns, row))
                for row in rows
            ]

        else:
            conn.commit()

            sql_result = {
                "affected_rows": cursor.rowcount
            }

        return {
            "sql_result": sql_result
        }
    except Exception as e:
        error(f"{e}")
        raise

    finally:
        if cursor:
            cursor.close()

        if conn:
            conn.close()


def format_result(state: State, max_retries: int = 3):
    llm = create_llm(temperature=0)
    prompt = render_prompt("sql_format_result.j2", question=state.question, sql_result=state.sql_result)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": prompt
            }
        ]
    )

    attempt = 0

    while attempt < max_retries:
        try:
            response = llm.invoke([message])

            content = response.content.strip()

            if not content:
                raise ValueError("LLM returned empty response.")

            result = json.loads(content)

            final_answer = result.get("final_answer")

            if not final_answer:
                raise ValueError("Missing final_answer field.")

            success("FormatResult completed")

            return {
                "final_answer": final_answer
            }

        except Exception as e:
            attempt += 1

            if attempt >= max_retries:
                raise RuntimeError(
                    f"FormatResult failed after {max_retries} attempts: {e}"
                )

            sleep_time = (2 ** attempt) + random.uniform(0, 1)

            error(
                f"FormatResult failed (attempt {attempt}), retrying in {sleep_time:.2f}s: {e}"
            )

            time.sleep(sleep_time)

def debug_state(state):
    print("\n" + "=" * 50)

    print("QUESTION:")
    print(state.question)

    print("\nCONTEXT MESSAGES:")

    if not state.context_messages:
        print("EMPTY")

    else:
        for i, msg in enumerate(state.context_messages):
            print(
                f"\n[{i}] {msg.type.upper()}:"
            )

            print(msg.content)
    print("\nPARSE INTENT:")
    if state.parse_intent:
        print(
            state.parse_intent.model_dump_json(
                indent=2,
                ensure_ascii=False
            )
        )
    else:
        print("NONE")

    print("\nSQL:")
    if state.generate_sql:
        print(state.generate_sql.sql)
    else:
        print("NONE")

    print("\nSQL RESULT:")
    if state.sql_result:
        print(state.sql_result)
    else:
        print("NONE")

    print("\nFINAL ANSWER:")
    if state.final_answer:
        print(state.final_answer)
    else:
        print("NONE")

    print("=" * 50)
