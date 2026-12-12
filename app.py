import os
from dataclasses import dataclass, field
from typing import List
import streamlit as st
from google import genai
from pydantic import BaseModel, Field

MODEL_NAME = "gemini-3.5-flash-lite"
client = genai.Client()

MODE_INSTRUCTIONS = {
    "Auto": (
        "Detect what the student needs from their question (concept explanation, step-by-step guide, "
        "comparison, debugging help, or practice quiz) and format the answer clearly for that exact type."
    ),
    "Concept": (
        "Explain the core idea in plain language first, connect it to the notes, give a concrete example, "
        "and mention a common misconception."
    ),
    "Step-by-Step": (
        "Break the answer into clear numbered steps from start to finish, include a concrete example, "
        "and highlight one step where students often slip up."
    ),
    "Compare": (
        "Compare the items side-by-side (similarities, key differences, and when to choose each), "
        "grounded in the notes where relevant."
    ),
    "Debug": (
        "Identify the likely root cause of the issue or error, show how to fix it clearly, "
        "and note an edge case to watch out for."
    ),
    "Quiz Me": (
        "Create 2–3 focused practice questions based on the notes and topic, with hints or clear explanations "
        "so the student can test themselves."
    ),
}


class VerificationResult(BaseModel):
    passed: bool = Field(
        description="True only if the response matches the question/mode, stays accurate to notes/fundamentals, and is clear."
    )
    feedback: str = Field(description="Specific missing points or fixes if not passed.")


@dataclass
class WorkflowState:
    topic: str
    mode: str = "Auto"
    sources: str = ""
    draft: str = ""
    critique: str = ""
    passed: bool = False
    retries: int = 0
    max_retries: int = 2
    logs: List[str] = field(default_factory=list)


def researcher_node(state: WorkflowState) -> WorkflowState:
    state.logs.append("Step 1 (Researcher): Reading local notes.txt...")
    if os.path.exists("notes.txt"):
        with open("notes.txt", "r", encoding="utf-8") as f:
            state.sources = f.read().strip()
    else:
        state.sources = "No notes.txt found. Rely only on standard textbook fundamentals."
    return state


def writer_node(state: WorkflowState) -> WorkflowState:
    state.logs.append(f"Step 2 (Writer - Attempt {state.retries + 1}, Mode: {state.mode}): Drafting response...")
    mode_rule = MODE_INSTRUCTIONS.get(state.mode, MODE_INSTRUCTIONS["Auto"])
    prompt = f"""
    You are a helpful study assistant for students.
    Student question / topic: {state.topic}
    Selected mode: {state.mode}
    Style instructions: {mode_rule}

    Reference notes (use when relevant; if something is not in the notes, note clearly that it uses general fundamentals):
    {state.sources}

    Previous reviewer feedback to fix (if any):
    {state.critique}
    """
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    state.draft = response.text
    return state


def verifier_node(state: WorkflowState) -> WorkflowState:
    state.logs.append("Step 3 (Verifier): Checking response quality and alignment...")
    mode_rule = MODE_INSTRUCTIONS.get(state.mode, MODE_INSTRUCTIONS["Auto"])
    prompt = f"""
    Evaluate whether the response properly answers the student's question:
    Question / topic: {state.topic}
    Mode: {state.mode}
    Expected style: {mode_rule}

    Check:
    1. Does it directly and helpfully answer what the student asked?
    2. Does it match the requested mode/style without unnecessary fluff?
    3. Is it accurate and consistent with the reference notes?

    Draft to review:
    {state.draft}
    """
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": VerificationResult,
        },
    )
    result = response.parsed
    state.passed = result.passed
    state.critique = result.feedback
    state.retries += 1
    state.logs.append(f"Verifier result -> Passed: {state.passed} | Feedback: {state.critique}")
    return state


def run_workflow(topic: str, mode: str) -> WorkflowState:
    state = WorkflowState(topic=topic, mode=mode)
    state = researcher_node(state)

    while True:
        state = writer_node(state)
        state = verifier_node(state)
        if state.passed or state.retries >= state.max_retries:
            break
    return state


st.set_page_config(page_title="Self-Checking AI Study Agent", layout="centered")
st.title("Self-Checking AI Study Agent")
st.caption("Multi-step workflow: Researcher → Writer → Verifier")

mode_input = st.selectbox(
    "Choose how you want it explained:",
    options=list(MODE_INSTRUCTIONS.keys()),
)
topic_input = st.text_input(
    "Ask any study question or enter a topic:",
    placeholder="e.g., Compare stack vs heap, or Quiz me on pointers",
)

if st.button("Run Agent Workflow") and topic_input.strip():
    with st.spinner("Running agent steps..."):
        final_state = run_workflow(topic_input.strip(), mode_input)

    st.subheader("Agent Execution Trace")
    for entry in final_state.logs:
        st.write(f"- {entry}")

    st.subheader("Final Verified Response")
    st.markdown(final_state.draft)