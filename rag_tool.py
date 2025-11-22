# rag_tool.py

"""
RAG tool for your Quality Control Assistant USING CHROMA DB (new API).

- Uses Chroma PersistentClient (no deprecated Settings)
- Stores doc chunks in a local Chroma collection
- Uses OpenAIEmbeddings + ChatOpenAI
- Exposes:
    - rag_answer_tool(query: str)
    - get_rag_tool_schema()
    - get_all_qc_tools_with_rag()
"""

import os
from typing import Dict, Any, List

from dotenv import load_dotenv

import chromadb
import uuid

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


# -----------------------------------------------------------
# 1. Load API Key
# -----------------------------------------------------------

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env")


# -----------------------------------------------------------
# 2. Documentation Base
# -----------------------------------------------------------

RAW_DOCS = [
    # High-level system overview
    """
    SYSTEM OVERVIEW:
    This quality control assistant uses three core machine learning models
    together with a language model to support production decisions.

    1) Defect Probability Model:
       - Input: batch-level measurements such as thickness, weight, temperature,
         humidity, machine speed and operator experience.
       - Output: probability between 0 and 1 indicating how likely the batch
         is to be defective.
       - Typical interpretation:
           - 0.0 - 0.3: low risk, batch is likely okay.
           - 0.3 - 0.6: medium risk, consider closer inspection.
           - 0.6 - 1.0: high risk, batch should be flagged or manually checked.

    2) Root Cause Classifier:
       - Input: process and environment information such as temperature deviation,
         vibration level, moisture, operator experience, material quality,
         shift and machine ID.
       - Output: most likely root cause category among:
         MATERIAL, MACHINE, HUMAN, ENVIRONMENT.
       - Example:
         - MATERIAL: issues with raw material quality or batch variation.
         - MACHINE: mechanical problems, misalignment, abnormal vibration.
         - HUMAN: operator errors, configuration mistakes, fatigue.
         - ENVIRONMENT: humidity, temperature or external conditions.

    3) Risk Forecast Model:
       - Input: summary statistics from the last 24 hours such as average
         temperature, temperature variability, vibration spikes, number of
         unplanned stops, recent defect rate and operator changes.
       - Output: risk score between 0 and 1 for upcoming operational issues.

    The language model acts as an orchestrator:
    - It decides whether to answer directly using documentation (RAG),
      or to call one or more of the ML tools for predictions.
    """,

    # Feature-level explanation
    """
    FEATURE DEFINITIONS:

    thickness:
        - Average product thickness in centimeters.
        - Values far from the target thickness indicate potential quality issues.

    weight:
        - Average weight of the product in kilograms.
        - Large deviations can correlate with defects.

    temperature:
        - Average process temperature in degrees Celsius during production.
        - Too high or too low temperature increases the chance of defects.

    humidity:
        - Ambient humidity in percent.
        - Extreme humidity can affect material behavior and curing.

    machine_speed:
        - Production speed in units per hour.
        - Very high speeds can cause mechanical stress and less stable quality.

    operator_experience:
        - Operator experience in years.
        - Less experience is often associated with a higher defect probability.

    temp_deviation:
        - Difference between actual and target process temperature.
        - Larger deviations suggest process instability.

    vibration_level:
        - Average vibration index of the machine, scaled between 0 and 1.
        - High values can indicate mechanical issues.

    moisture_level:
        - Ambient moisture level, scaled between 0 and 1.
        - Affects drying, curing and some material properties.

    material_batch_quality:
        - Quality score of the material batch, between 0 and 1.
        - Low quality increases the chance that MATERIAL is the root cause.

    avg_temp, temp_std:
        - Average and standard deviation of temperature over the last 24 hours.
        - High variability can increase risk.

    vibration_spikes:
        - Count of abnormal vibration events.
        - More spikes typically mean higher operational risk.

    unplanned_stops:
        - Number of unexpected machine stops.
        - Related to stability and upcoming failure risk.

    defect_rate_last_24h:
        - Fraction of defective units in the last 24 hours, from 0 to 1.

    operator_changes:
        - Number of operator handovers.
        - Frequent changes can sometimes correlate with instability.
    """,

    # Usage guidelines and recommended actions
    """
    USAGE GUIDELINES AND ACTION SUGGESTIONS:

    Defect Probability Model:
        - Use this when you want to know how risky a specific batch is.
        - It is computed from current batch measurements.
        - Example questions:
            - "Is batch 42 risky?"
            - "What is the defect probability for this configuration?"
        - If probability > 0.6:
            - Flag the batch for manual inspection.
            - Consider slowing down the machine or adjusting temperature.
        - If probability between 0.3 and 0.6:
            - Monitor closely.
            - Check recent risk scores and root cause analysis.
        - If probability < 0.3:
            - Batch is likely safe, but still monitor periodic metrics.

    Root Cause Classifier:
        - Use this after a quality issue or anomaly has been observed.
        - It helps you understand the most likely driver:
          MATERIAL, MACHINE, HUMAN or ENVIRONMENT.
        - Example questions:
            - "What is the probable root cause for the last incident?"
            - "Is this more likely a material issue or a machine problem?"
        - The class probabilities can be used to prioritize investigation.

    Risk Forecast Model:
        - Use this when you want a forward-looking risk estimate
          for the next shift or next 24 hours.
        - It is based on aggregated historical metrics.
        - Example questions:
            - "How risky is the next 24 hours?"
            - "Should we schedule preventive maintenance soon?"
        - High risk scores suggest:
            - Planning inspections.
            - Reducing load or speed.
            - Reviewing recent unplanned stops and vibration spikes.

    General:
        - RAG-based responses are used for:
          - explaining the meaning of fields,
          - describing how models behave,
          - clarifying thresholds and recommendations,
          - answering "how does this system work?"

        - Tool calls to the ML models are used when:
          - you provide concrete numeric values or batch context,
          - you ask for a prediction, probability, root cause or risk score.
    """,

    # Example FAQs
    """
    FAQ EXAMPLES:

    Q: When should I use defect probability vs risk score?
    A: Use defect probability for a specific batch (current production).
       Use risk score when thinking about upcoming issues over a time window
       based on recent history.

    Q: Can the models guarantee 100% accuracy?
    A: No. They are trained on historical synthetic or real data and provide
       probabilistic estimates. They are decision-support tools, not
       replacements for human judgment.

    Q: Why can't a large language model directly predict the defect rate?
    A: The language model does not see the raw numeric sensor data in its
       training and cannot learn patterns specific to your line. The ML models
       are trained precisely on those numeric patterns and are therefore
       specialized for this use case.

    Q: When should I ask the assistant for an explanation instead of a prediction?
    A: If you want to understand what a feature or score means, or how the
       system behaves, ask a natural-language question and the assistant will
       use the documentation via RAG instead of calling a model.
    """
]


# -----------------------------------------------------------
# 3. Create ChromaDB Persistent Client (new style)
# -----------------------------------------------------------

CHROMA_DIR = "./chroma_rag_store"

client = chromadb.PersistentClient(path=CHROMA_DIR)

collection = client.get_or_create_collection(
    name="qc_docs",
    metadata={"description": "Quality Control Assistant documentation"}
)


# -----------------------------------------------------------
# 4. Split docs → embed → store in Chroma
# -----------------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

docs = text_splitter.create_documents(RAW_DOCS)
docs_text = [d.page_content for d in docs]

embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

# Only embed if collection is empty (or obviously under-populated)
if collection.count() < len(docs_text):
    print("Populating ChromaDB with QC docs...")
    for i, chunk in enumerate(docs_text):
        emb = embeddings.embed_query(chunk)
        collection.add(
            ids=[str(uuid.uuid4())],
            metadatas=[{"source": f"doc_chunk_{i}"}],
            documents=[chunk],
            embeddings=[emb],
        )
    print("ChromaDB populated.")


# -----------------------------------------------------------
# 5. LLM for answering
# -----------------------------------------------------------

_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=OPENAI_API_KEY)


def rag_answer_tool(query: str) -> Dict[str, Any]:
    """
    Answer a question using documents stored in ChromaDB.
    """
    query_embedding = embeddings.embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=4
    )

    retrieved_docs = results.get("documents", [[]])[0]
    context = "\n\n---\n\n".join(retrieved_docs)

    prompt = (
        "You are a Quality Control AI documentation assistant.\n"
        "Use ONLY the context below to answer the question.\n"
        "If the answer is not present in the context, say you don't know based on current docs.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{query}\n\n"
        "ANSWER:"
    )

    response = _llm.invoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)

    return {
        "answer": answer,
        "source_info": "Answer generated via ChromaDB RAG over model and system documentation.",
    }


# -----------------------------------------------------------
# 6. Tool schema for LangGraph / LLM tool-calling
# -----------------------------------------------------------

def get_rag_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "quality_control_rag",
            "description": (
                "Use this tool to answer questions about the models, features, "
                "thresholds, actions, or how the quality control assistant works. "
                "It does not run predictions; it explains."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language question about the system or models."
                    }
                },
                "required": ["query"],
            },
        },
    }


def get_all_qc_tools_with_rag() -> List[Dict[str, Any]]:
    """
    Optional helper: if you have ml_tools.py in the same folder,
    this will return schemas for all three ML tools + this RAG tool.
    """
    from ml_tools import (
        get_defect_probability_tool_schema,
        get_root_cause_tool_schema,
        get_risk_forecast_tool_schema,
    )

    return [
        get_defect_probability_tool_schema(),
        get_root_cause_tool_schema(),
        get_risk_forecast_tool_schema(),
        get_rag_tool_schema(),
    ]


# -----------------------------------------------------------
# 7. Manual Test
# -----------------------------------------------------------

if __name__ == "__main__":
    q = "What does defect probability mean and when should I worry?"
    print("Query:", q)
    print("Answer:", rag_answer_tool(q)["answer"])
