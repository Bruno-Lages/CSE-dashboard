# pages/Qwen3_Chat.py

import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
import torch
from threading import Thread
import time, re

# Page setup
st.set_page_config(page_title="Qwen3 Local Chat", page_icon="🧠", layout="wide")

# -----------------------------
# 1. Load model (cached)
# -----------------------------
@st.cache_resource
def load_model():
    model_name = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return tokenizer, model

tokenizer, model = load_model()

# -----------------------------
# 2. Initialize chat state
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant.\n"
                "Think step by step between <think>...</think> tags before answering."
            )
        }
    ]

# -----------------------------
# 3. Display previous messages
# -----------------------------
for msg in st.session_state.messages[1:]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# 4. Handle user input
# -----------------------------
if user_input := st.chat_input("Ask me something..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").markdown(user_input)

    with st.chat_message("assistant"):
        thinking_box = st.empty()
        answer_box = st.empty()

        prompt = tokenizer.apply_chat_template(
            st.session_state.messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=768,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

        thread = Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        buffer, reasoning, answer, in_think = "", "", "", False

        for token in streamer:
            buffer += token

            # detect reasoning
            if "<think>" in buffer:
                in_think = True
                buffer = buffer.replace("<think>", "")
            if "</think>" in buffer:
                reasoning += buffer.split("</think>")[0]
                buffer = buffer.split("</think>")[-1]
                in_think = False

            if in_think:
                reasoning += token
                thinking_box.markdown(
                    f"<div style='color:#333;padding:12px;"
                    f"border-radius:8px;font-family:sans-serif;font-size:0.9em;'>"
                    f"🤔 {reasoning.strip()}</div>",
                    unsafe_allow_html=True,
                )
            else:
                clean_token = token.replace("</think>", "").replace("<think>", "")
                answer += clean_token
                answer_box.markdown(answer + "▌")

        time.sleep(0.01)
        thinking_box.empty()

        final_answer = re.sub(r"</?think>", "", answer).strip()
        answer_box.markdown(final_answer)

        clean_reasoning = re.sub(r"</?think>", "", reasoning).strip()
        if clean_reasoning:
            with st.expander("🧩 Model reasoning", expanded=False):
                st.markdown(clean_reasoning)

        st.session_state.messages.append({"role": "assistant", "content": final_answer})
