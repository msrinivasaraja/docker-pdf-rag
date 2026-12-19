import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")
st.title("📄 PDF RAG Assistant")
st.caption("Powered by HuggingFace Embeddings + FAISS + GPT-4o mini")

with st.sidebar:
    st.header("Controls")
    top_k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=8, value=4)
    if st.button("Rebuild PDF Index"):
        with st.spinner("Re-embedding PDF..."):
            res = requests.post(f"{API_URL}/reindex", timeout=300)
            if res.ok:
                st.success("Index rebuilt.")
            else:
                st.error(res.text)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDF...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching PDF and generating answer..."):
            res = requests.post(
                f"{API_URL}/ask",
                json={"question": question, "k": top_k},
                timeout=120,
            )
            if res.ok:
                data = res.json()
                answer = data["answer"]
                st.markdown(answer)

                if data.get("sources"):
                    with st.expander("Retrieved Sources"):
                        for src in data["sources"]:
                            page_num = src["page"] + 1 if src["page"] is not None else "?"
                            st.markdown(f"**Page {page_num}:** {src['snippet']}...")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                st.error(f"API error: {res.text}")