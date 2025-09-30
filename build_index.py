# build_index.py
import os
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()  # pulls OPENAI_API_KEY from .env if present

# 1) Load documents from ./data
docs = []
data_dir = "data"
for fname in os.listdir(data_dir):
    path = os.path.join(data_dir, fname)
    if fname.lower().endswith(".pdf"):
        docs.extend(PyPDFLoader(path).load())
    elif fname.lower().endswith(".txt"):
        docs.extend(TextLoader(path, encoding="utf-8").load())

print(f"✅ Loaded {len(docs)} documents")

# 2) Chunk into manageable pieces
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(f"✅ Split into {len(chunks)} chunks")

# 3) Embed + build FAISS
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")  # current recommended small model
db = FAISS.from_documents(chunks, embedding=embeddings)

# 4) Save index
db.save_local("faiss_index")
print("✅ Saved FAISS index to ./faiss_index")