# 📡 Telecom Customer Care Chatbot (RAG)

A Retrieval-Augmented Generation (RAG) chatbot that answers telecom customer support questions using FAQs, PDF documents, and previous support tickets.

## 🚀 Live Demo

🔗 **Coming Soon:** https://your-streamlit-app.streamlit.app

## ✨ Features

- Answer telecom customer queries
- Retrieves information from FAQs
- Searches PDF guides
- Uses previous support tickets
- Powered by LangChain, ChromaDB, and Groq

## 🛠️ Tech Stack

- Python
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Groq LLM
- SQLite

## 📂 Project Structure

```
project_telecom/
│── app.py
│── main.py
│── rag_chain.py
│── retriever.py
│── ingest_faq.py
│── ingest_pdf.py
│── ingest_tickets.py
│── data/
│── chroma_store/
```

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/project_telecom.git
cd project_telecom

pip install -r requirements.txt
```

## ▶️ Run

```bash
python ingest_faq.py
python ingest_pdf.py
python ingest_tickets.py
python main.py
```

## 💬 Sample Question

```
How do I avoid SIM swap fraud?
```

## 📜 License

This project is for learning and educational purposes.