"""The web page. Run with:  streamlit run app.py"""
import os

import streamlit as st

import rag

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

api_key = st.sidebar.text_input("Gemini API key", type="password",
                                value=os.getenv("GEMINI_API_KEY", ""))
file = st.sidebar.file_uploader("Upload a PDF", type="pdf")

if not api_key or file is None:
    st.info("Enter your API key and upload a PDF in the sidebar.")
    st.stop()

# Read the PDF only once, and again only when a different file is uploaded.
if st.session_state.get("file_id") != file.file_id:
    try:
        with st.spinner("Reading your PDF..."):
            st.session_state.index = rag.build_index(file, api_key)
    except Exception as error:
        st.error(str(error))
        st.stop()
    st.session_state.file_id = file.file_id
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["text"])

question = st.chat_input("Ask a question about your PDF")
if question:
    st.chat_message("user").write(question)
    try:
        with st.spinner("Thinking..."):
            reply, sources = rag.answer(question, *st.session_state.index, api_key)
    except Exception as error:
        st.error(str(error))
        st.stop()
    with st.chat_message("assistant"):
        st.write(reply)
        with st.expander("Text used for this answer"):
            for source in sources:
                st.caption(f"Page {source['page']}: {source['text'][:300]}...")
    st.session_state.messages += [
        {"role": "user", "text": question},
        {"role": "assistant", "text": reply},
    ]
