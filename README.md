# 🤖 Smart QueryBot (RAG)

Query across your PDFs/text using **LangChain + OpenAI + FAISS**, with a clean Streamlit UI.

## How it works

1. Chunk documents
2. Embed with `text-embedding-3-small`
3. Store in FAISS
4. Retrieve top-k chunks and answer with `gpt-4o-mini`

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=YOUR_KEY" > .env
```

## 📸 Demo

### Single Question

**Question:** _What are the types of machine learning?_  
\*_Answer (from QueryBot):_

![Single Question Demo](screenshots/demo_single.png)

---

### With Chat History

QueryBot also keeps context across multiple questions.

![Chat History Demo](screenshots/demo_history.png)
