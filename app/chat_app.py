"""Streamlit chat front end for a vLLM OpenAI-compatible server.

Run locally:   streamlit run app/chat_app.py
Configure with VLLM_BASE_URL (default http://localhost:8000/v1) and,
optionally, MODEL_NAME and VLLM_API_KEY.
"""
from __future__ import annotations

import os
import time

import streamlit as st

from llm_client import GenerationConfig, VLLMClient, build_messages

BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.getenv("VLLM_API_KEY") or None

st.set_page_config(page_title="LLM Chat", page_icon=":speech_balloon:", layout="centered")


@st.cache_resource
def get_client() -> VLLMClient:
    return VLLMClient(BASE_URL, api_key=API_KEY)


client = get_client()

with st.sidebar:
    st.header("Inference settings")
    healthy = client.health()
    st.caption(f"Endpoint: `{BASE_URL}`")
    st.markdown("Server: **ready**" if healthy else "Server: **not reachable**")
    models = []
    if healthy:
        try:
            models = client.list_models()
        except Exception as exc:  # surfaced in the UI, never hidden
            st.error(f"Could not list models: {exc}")
    preferred = os.getenv("MODEL_NAME")
    options = models or ([preferred] if preferred else [])
    model = st.selectbox("Model", options, index=options.index(preferred) if preferred in options else 0) if options else None
    system_prompt = st.text_area("System prompt", "You are a helpful, concise assistant.")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.05)
    max_tokens = st.slider("Max new tokens", 64, 2048, 512, 64)
    if st.button("Clear conversation"):
        st.session_state.history = []

st.title("LLM Chat")
st.caption("Streamlit front end · vLLM inference on GPU")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

prompt = st.chat_input("Ask something", disabled=model is None)
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    messages = build_messages(system_prompt, st.session_state.history)
    config = GenerationConfig(temperature=temperature, max_tokens=max_tokens)

    with st.chat_message("assistant"):
        placeholder, reply = st.empty(), ""
        start, first_token = time.perf_counter(), None
        try:
            for delta in client.stream_chat(model, messages, config):
                if first_token is None:
                    first_token = time.perf_counter() - start
                reply += delta
                placeholder.markdown(reply + "▌")
            placeholder.markdown(reply)
            total = time.perf_counter() - start
            if first_token is not None:
                st.caption(f"First token {first_token:.2f} s · total {total:.2f} s")
        except Exception as exc:
            placeholder.error(f"Generation failed: {exc}")
    if reply:
        st.session_state.history.append({"role": "assistant", "content": reply})
