# app.py
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

load_dotenv()

st.set_page_config(page_title="Smart QueryBot", page_icon="🤖")
st.title("🤖 Smart QueryBot")
st.caption("Ask questions about your documents (RAG: FAISS + OpenAI + LangChain)")

# 1) Rehydrate FAISS
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# NOTE: allow_dangerous_deserialization is required when loading FAISS indices saved locally.
db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)  # per LangChain docs
retriever = db.as_retriever(search_kwargs={"k": 4})  # tune k if needed
# (FAISS save/load reference) :contentReference[oaicite:5]{index=5}

# 2) LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # fast + affordable chat model
# (gpt-4o-mini is a current small omni model) :contentReference[oaicite:6]{index=6}

# 3) RetrievalQA chain (simple "stuff" pattern)
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True
)

# 4) Minimal chat UI with history
if "history" not in st.session_state:
    st.session_state.history = []

query = st.text_input("Your question", placeholder="e.g., Summarize chapter 2…")
if st.button("Ask") and query:
    with st.spinner("Thinking..."):
        result = qa(query)
    st.session_state.history.append((query, result))

# 5) Render history
for q, r in st.session_state.history[::-1]:
    st.markdown(f"**You:** {q}")
    st.markdown(f"**Answer:** {r['result']}")
    if "source_documents" in r:
        with st.expander("Sources"):
            for i, d in enumerate(r["source_documents"], 1):
                meta = d.metadata
                src = meta.get("source", "unknown")
                page = meta.get("page", None)
                st.write(f"{i}. {src}" + (f" — page {page}" if page is not None else ""))
    st.markdown("---")
