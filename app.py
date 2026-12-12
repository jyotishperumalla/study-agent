import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from google import genai
from pydantic import BaseModel, Field

from db import create_thread, get_messages, get_threads, init_db, save_message

MODEL_NAME = "gemini-3.5-flash-lite"


def load_api_key() -> str:
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass

    key_file = Path(__file__).resolve().parent / "api key of gemini.txt"
    if key_file.exists():
        for line in key_file.read_text(encoding="utf-8").splitlines():
            cleaned = line.strip()
            if cleaned and not cleaned.startswith("$env:"):
                return cleaned
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key.splitlines()[0].strip()
    raise ValueError("Missing Gemini API key in 'api key of gemini.txt' or GEMINI_API_KEY.")


client = genai.Client(api_key=load_api_key())

MODE_INSTRUCTIONS = {
    "Auto": (
        "Detect what the student needs from their question (concept explanation, step-by-step guide, "
        "comparison, debugging help, quiz grading, or practice quiz) and format the answer clearly for that exact type."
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
        "Create 2–3 focused practice questions based on the notes and topic WITHOUT revealing the answers yet "
        "so the student can attempt them first. If the previous tutor message already asked quiz questions and "
        "the student is replying with answers, grade each attempted question (Correct, Partially Correct, or "
        "Needs Review), show the score, and explain why each answer is right or wrong."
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
    history_text: str = ""
    sources: str = ""
    draft: str = ""
    critique: str = ""
    passed: bool = False
    retries: int = 0
    max_retries: int = 2
    logs: List[str] = field(default_factory=list)


def format_history(messages: List[Dict[str, Any]], max_turns: int = 8) -> str:
    recent = messages[-max_turns:]
    if not recent:
        return "No prior messages in this session."
    lines = []
    for msg in recent:
        role = "Student" if msg.get("role") == "user" else "Tutor"
        content = str(msg.get("content", "")).strip()
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def researcher_node(state: WorkflowState) -> WorkflowState:
    state.logs.append("Step 1 (Researcher): Reading local notes.txt...")
    notes_path = Path(__file__).resolve().parent / "notes.txt"
    if notes_path.exists():
        state.sources = notes_path.read_text(encoding="utf-8").strip()
    else:
        state.sources = "No notes.txt found. Rely only on standard textbook fundamentals."
    return state


def writer_node(state: WorkflowState) -> WorkflowState:
    state.logs.append(f"Step 2 (Writer - Attempt {state.retries + 1}, Mode: {state.mode}): Drafting response...")
    mode_rule = MODE_INSTRUCTIONS.get(state.mode, MODE_INSTRUCTIONS["Auto"])
    prompt = f"""
    You are a helpful, interactive study tutor for students in a single ongoing study session.
    Current student question / topic(s): {state.topic}
    Selected mode: {state.mode}
    Style instructions: {mode_rule}

    Conversation history so far (use this to answer follow-up doubts, grade quiz answers, and track multiple topics):
    {state.history_text}

    Reference notes (use when relevant; if something is not in the notes, note clearly that it uses general fundamentals):
    {state.sources}

    Previous reviewer feedback to fix (if any):
    {state.critique}

    Formatting & tutor rules:
- If the previous tutor message gave quiz questions and the student is submitting answers, grade every attempted question clearly (Correct, Partially Correct, or Needs Review), state the score, and explain why each answer is right or wrong.
- When generating a new quiz, ask 2–3 clear practice questions without spoiling the answers right away so the student can try first.
- If the student asks about multiple topics or follow-up doubts, organize each topic clearly with headings or bullet points while connecting back to earlier explanations when relevant.
- End your response with 1–2 short, helpful follow-up prompts (for example, checking understanding, offering a quick practice question, or asking whether to go deeper on a topic or move to another topic).
    """
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    state.draft = response.text or ""
    return state


def verifier_node(state: WorkflowState) -> WorkflowState:
    state.logs.append("Step 3 (Verifier): Checking response quality and alignment...")
    mode_rule = MODE_INSTRUCTIONS.get(state.mode, MODE_INSTRUCTIONS["Auto"])
    prompt = f"""
    Evaluate whether the draft response properly answers the student's latest message in context of the conversation:
    Latest question / topic(s): {state.topic}
    Mode: {state.mode}
    Expected style: {mode_rule}

    Recent conversation context:
    {state.history_text}

    Check:
1. Does it directly and helpfully answer what the student asked (including follow-up doubts, quiz answers/grading, or multiple topics)?
2. Does it match the requested mode/style without unnecessary fluff, and include a helpful follow-up prompt at the end?
3. Is it accurate and consistent with the reference notes and earlier turns?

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
    if result is not None:
        state.passed = bool(result.passed)
        state.critique = str(result.feedback)
    else:
        state.passed = True
        state.critique = ""
    state.retries += 1
    state.logs.append(f"Verifier result -> Passed: {state.passed} | Feedback: {state.critique}")
    return state


def run_workflow(topic: str, mode: str, history_text: str) -> WorkflowState:
    state = WorkflowState(topic=topic, mode=mode, history_text=history_text)
    state = researcher_node(state)

    while True:
        state = writer_node(state)
        state = verifier_node(state)
        if state.passed or state.retries >= state.max_retries:
            break
    return state


st.set_page_config(page_title="Self-Checking AI Study Agent", layout="centered")
init_db()

if "sid" not in st.query_params:
    st.query_params["sid"] = str(uuid.uuid4())[:8]
device_id = str(st.query_params["sid"])

if "current_thread_id" not in st.session_state:
    st.session_state.current_thread_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Self-Checking AI Study Agent")
st.caption("Multi-step workflow: Researcher → Writer → Verifier (with saved topics & quiz grading)")

with st.sidebar:
    st.header("Study Session Controls")
    if st.button("+ New Study Session", use_container_width=True):
        st.session_state.current_thread_id = None
        st.session_state.messages = []
        st.rerun()

    mode_input = st.selectbox(
        "Choose how you want it explained:",
        options=list(MODE_INSTRUCTIONS.keys()),
    )
    show_traces = st.checkbox("Show Agent Execution Trace", value=False)

    st.subheader("Past Topics")
    past_threads = get_threads(device_id)
    if not past_threads:
        st.caption("No saved topics yet. Ask a doubt to start.")
    else:
        for thread in past_threads:
            if st.button(
                thread["title"],
                key=f"thread_{thread['id']}",
                use_container_width=True,
            ):
                st.session_state.current_thread_id = thread["id"]
                st.session_state.messages = get_messages(thread["id"])
                st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_traces and msg.get("logs"):
            with st.expander("Agent Execution Trace"):
                for entry in msg["logs"]:
                    st.write(f"- {entry}")

user_prompt = st.chat_input("Ask a topic, multiple topics, a follow-up doubt, or quiz answers...")

if user_prompt and user_prompt.strip():
    clean_prompt = user_prompt.strip()
    history_before_turn = format_history(st.session_state.messages)

    if st.session_state.current_thread_id is None:
        st.session_state.current_thread_id = create_thread(device_id, clean_prompt)

    save_message(st.session_state.current_thread_id, "user", clean_prompt)
    st.session_state.messages.append({"role": "user", "content": clean_prompt})
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running Researcher → Writer → Verifier..."):
            final_state = run_workflow(clean_prompt, mode_input, history_before_turn)
        st.markdown(final_state.draft)
        if show_traces:
            with st.expander("Agent Execution Trace"):
                for entry in final_state.logs:
                    st.write(f"- {entry}")

    save_message(st.session_state.current_thread_id, "assistant", final_state.draft)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_state.draft,
            "logs": final_state.logs,
        }
    )