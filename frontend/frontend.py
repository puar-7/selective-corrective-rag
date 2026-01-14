import streamlit as st
import requests
import json
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Agentic RAG System", layout="wide")

st.title(" Agentic RAG System")


# Sidebar
with st.sidebar:
    st.header("📂 Document Upload")
    uploaded_files = st.file_uploader("Choose PDF/TXT", type=["pdf", "txt"], accept_multiple_files=True)

    if uploaded_files:
        if st.button("Process Documents"):
            with st.spinner("Processing..."):
                for file in uploaded_files: #dict is created
                    files = {"file": (file.name, file, file.type)}
                    try:
                        requests.post(f"{API_URL}/upload", files=files)
                        st.success(f"✅ {file.name} uploaded")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    st.divider()
    if st.button("🗑️ Clear Database"):
        requests.delete(f"{API_URL}/clear")
        st.success("Database cleared!")
        st.rerun()

# Chat Interface (to store chat history) -- keeps msg persistent across reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("local_sources"):
            with st.expander("📄 View Relevant Local Sources"):
                for src in message["local_sources"]:
                    st.text(src["content"][:300] + "...")
        if message.get("web_sources"):
            with st.expander("🌐 View Web Sources"):
                for src in message["web_sources"]:
                    st.markdown(f"**{src['metadata'].get('url', 'Web')}**")
                    st.text(src["content"][:300] + "...")

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking (checking relevance & routing)..."):
            try:
                response = requests.post(f"{API_URL}/query", json={"question": prompt})
                if response.status_code == 200:
                    data = response.json()
                    st.markdown(data["answer"])
                    
                    # Save context for history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": data["answer"],
                        "local_sources": data.get("local_sources"),
                        "web_sources": data.get("web_sources")
                    })
                    
                    # Show sources immediately for this turn
                    if data.get("local_sources"):
                        with st.expander("📄 View Relevant Local Sources"):
                            for src in data["local_sources"]:
                                st.info(src["content"])
                    if data.get("web_sources"):
                        with st.expander("🌐 View Web Sources"):
                            for src in data["web_sources"]:
                                st.warning(f"Source: {src['metadata'].get('url')}\n\n{src['content']}")
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Connection Error: {e}")