# qc_agent.py

"""
LangGraph agent that routes between:
- Defect Probability ML model
- Root Cause ML model
- Risk Forecast ML model
- RAG docs tool (for explanations / FAQs)

The LLM decides when to:
- Call one of the ML tools (prediction)
- Use the RAG tool (documentation / FAQ)
"""

import os
from typing import Dict, Any, List

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent  # shows deprecation warning but works
from langchain_core.messages import BaseMessage

from ml_tools import (
    predict_defect_probability_tool,
    predict_root_cause_tool,
    predict_risk_score_tool,
)
from rag_tool import rag_answer_tool

# ---------------------------------------------------------
# 1. Load env and initialize base LLM
# ---------------------------------------------------------

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment. Please set it in .env")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.1,
    api_key=OPENAI_API_KEY,
)

# ---------------------------------------------------------
# 2. Wrap tools for LangGraph
# ---------------------------------------------------------

def defect_probability_tool(
    thickness: float,
    weight: float,
    temperature: float,
    humidity: float,
    machine_speed: float,
    operator_experience: int,
) -> Dict[str, Any]:
    """
    Use this when the user wants a DEFECT PROBABILITY for a specific batch.
    """
    return predict_defect_probability_tool(
        thickness=thickness,
        weight=weight,
        temperature=temperature,
        humidity=humidity,
        machine_speed=machine_speed,
        operator_experience=operator_experience,
    )


def root_cause_tool(
    temp_deviation: float,
    vibration_level: float,
    moisture_level: float,
    operator_experience: int,
    material_batch_quality: float,
    shift: str,
    machine_id: str,
) -> Dict[str, Any]:
    """
    Use this when the user wants the LIKELY ROOT CAUSE of a quality issue.
    """
    return predict_root_cause_tool(
        temp_deviation=temp_deviation,
        vibration_level=vibration_level,
        moisture_level=moisture_level,
        operator_experience=operator_experience,
        material_batch_quality=material_batch_quality,
        shift=shift,
        machine_id=machine_id,
    )


def risk_forecast_tool(
    avg_temp: float,
    temp_std: float,
    avg_vibration: float,
    vibration_spikes: int,
    unplanned_stops: int,
    defect_rate_last_24h: float,
    operator_changes: int,
) -> Dict[str, Any]:
    """
    Use this when the user wants a FORWARD-LOOKING RISK SCORE
    for upcoming operational issues, based on last 24h metrics.
    """
    return predict_risk_score_tool(
        avg_temp=avg_temp,
        temp_std=temp_std,
        avg_vibration=avg_vibration,
        vibration_spikes=vibration_spikes,
        unplanned_stops=unplanned_stops,
        defect_rate_last_24h=defect_rate_last_24h,
        operator_changes=operator_changes,
    )


def qc_rag_tool(query: str) -> Dict[str, Any]:
    """
    Use this when the user asks EXPLANATION / FAQ style questions.
    """
    return rag_answer_tool(query=query)


tools = [
    defect_probability_tool,
    root_cause_tool,
    risk_forecast_tool,
    qc_rag_tool,
]

SYSTEM_PROMPT = """
You are a Quality Control AI Assistant for a manufacturing / production line.

You can:
- Predict defect probability for specific batches.
- Classify likely root causes of issues (MATERIAL, MACHINE, HUMAN, ENVIRONMENT).
- Forecast upcoming operational risk scores.
- Explain how the models and features work using internal documentation (RAG).

Behavior:
- If the user asks 'what does this mean / how does it work', use qc_rag_tool.
- If the user gives numeric metrics and asks for a prediction, use the corresponding ML tool.
- Always explain your reasoning and keep answers clear and actionable.
"""

# ✅ This is what app.py will import
agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=SYSTEM_PROMPT,
)

# ---------------------------------------------------------
# 3. Helpers (optional, used in CLI / debugging)
# ---------------------------------------------------------

def chat_with_agent(
    user_message: str,
    history: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    Call LangGraph agent with optional conversation history.
    history: list of {"role": "user" | "assistant", "content": "..."}
    Returns the full state (including messages).
    """
    if history is None:
        history = []

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [
        {"role": "user", "content": user_message}
    ]

    state = {"messages": messages}
    result_state = agent.invoke(state)
    return result_state


def extract_assistant_text(agent_result: Dict[str, Any]) -> str:
    """
    From the LangGraph result state, extract the last assistant message as plain text.
    """
    messages = agent_result.get("messages", [])
    if not messages:
        return "I couldn't generate a response."

    last: BaseMessage = messages[-1]
    content = getattr(last, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    text_parts.append(str(part["text"]))
                elif "content" in part:
                    text_parts.append(str(part["content"]))
                else:
                    text_parts.append(str(part))
            else:
                txt = getattr(part, "text", None)
                if txt is not None:
                    text_parts.append(str(txt))
                else:
                    text_parts.append(str(part))
        if text_parts:
            return "\n".join(text_parts)
        return str(content)

    return str(content)


# ---------------------------------------------------------
# 4. Manual test (optional)
# ---------------------------------------------------------

if __name__ == "__main__":
    print("\n=== FAQ (RAG) ===")
    res1 = chat_with_agent("What does defect probability mean and when should I worry?")
    print(extract_assistant_text(res1))

    print("\n=== Defect prediction (ML) ===")
    res2 = chat_with_agent(
        "For this batch: thickness 0.96 cm, weight 10.2 kg, temperature 85 C, "
        "humidity 45%, machine speed 130 units/hour, operator has 1 year experience. "
        "What is the defect probability?"
    )
    print(extract_assistant_text(res2))

    print("\n=== Root cause (ML) ===")
    res3 = chat_with_agent(
        "Yesterday we saw an issue. Temp deviation was 7 C, vibration_level 0.9, "
        "moisture_level 0.35, operator_experience 1 year, material_batch_quality 0.75, "
        "shift NIGHT, machine M3. What is the likely root cause?"
    )
    print(extract_assistant_text(res3))

    print("\n=== Risk forecast (ML) ===")
    res4 = chat_with_agent(
        "In the last 24 hours: avg_temp 83 C, temp_std 4, avg_vibration 0.7, "
        "vibration_spikes 5, unplanned_stops 2, defect_rate_last_24h 0.18, "
        "operator_changes 2. What is the risk score for the next shift?"
    )
    print(extract_assistant_text(res4))
