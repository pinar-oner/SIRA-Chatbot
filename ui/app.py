import os
import json
import time
import requests
import streamlit as st

st.set_page_config(page_title="LLM Chat", page_icon="💬", layout="centered")

# -------- Defaults --------
DEFAULT_API_BASE = os.getenv("LLM_API_BASE", "http://localhost:8000")
DEFAULT_STREAM_PATH = os.getenv("LLM_STREAM_PATH", "/v1/chat/stream")
API_KEY_HEADER = os.getenv("LLM_API_KEY_HEADER", "x-api-key")
API_KEY = os.getenv("LLM_API_KEY", "")

st.title("💬 Chat with SIRA: Syria Insights and Response Assistant")
st.caption("Welcome! How can I help you today?")

with st.sidebar:
    st.subheader("Settings")
    api_base = st.text_input("API Base URL", DEFAULT_API_BASE, help="e.g., http://localhost:8000 or http://fastapi:8000")
    stream_path = st.text_input("SSE Path", DEFAULT_STREAM_PATH)
    api_key = st.text_input("API Key (optional)", API_KEY, type="password")
    system_prompt = st.text_area("System Prompt", "You are a helpful assistant.", height=120)
    if st.button("Clear chat"):
        st.session_state.messages = []

# Init history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

def auth_headers():
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers[API_KEY_HEADER] = api_key
    return headers

def call_stream_sse(system_text: str, user_text: str):
    url = f"{api_base.rstrip('/')}{stream_path}"
    payload = {"system": system_text, "question": user_text}
    with requests.post(url, headers=auth_headers(), json=payload, stream=True) as r:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            if not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
                if "error" in obj:
                    yield f"\n\n**Server error:** {obj['error']}"
                token = obj.get("content", "")
                if token:
                    yield token
            except json.JSONDecodeError:
                # raw text fallback
                yield data

if prompt := st.chat_input("Type your message…"):
    # user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # assistant streaming
    with st.chat_message("assistant"):
        placeholder = st.empty()
        acc = ""
        try:
            for piece in call_stream_sse(system_prompt, prompt):
                acc += piece
                placeholder.markdown(acc + "▌")
                time.sleep(0.01)
            placeholder.markdown(acc)
        except Exception as e:
            st.error(f"Streaming error: {e}")
            acc = ""

    if acc:
        st.session_state.messages.append({"role": "assistant", "content": acc})
