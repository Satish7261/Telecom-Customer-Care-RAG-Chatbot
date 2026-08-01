# 📡 Telecom Customer Care RAG Chatbot

An AI-powered **Retrieval-Augmented Generation (RAG)** chatbot that answers telecom customer support queries using FAQs, PDF guides, and historical support tickets.

---

## 🚀 Live Demo

🔗 **Try it here:**  
https://telecom-customer-care-rag-chatbot-mb5zlehx73jhazdoqjrqjl.streamlit.app/

---

## ✨ Features

- 💬 AI-powered telecom customer support
- 📄 Retrieves information from PDF guides
- ❓ Answers FAQ-based queries
- 🎫 Uses previous customer support tickets
- 🔍 Semantic search with ChromaDB
- 🤖 Powered by Groq LLM and HuggingFace Embeddings

---

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Groq LLM
- SQLite

---

## 📂 Project Structure

```text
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
│── requirements.txt
│── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Satish7261/telecom-customer-care-rag-chatbot.git

cd telecom-customer-care-rag-chatbot

pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python ingest_faq.py
python ingest_pdf.py
python ingest_tickets.py

streamlit run app.py
```

---

## 💬 Sample Questions

- How do I avoid SIM swap fraud?
- How can I activate international roaming?
- What should I do if my SIM card is lost?
- How do I check my data balance?

---

## 📜 License

This project is created for learning and educational purposes.