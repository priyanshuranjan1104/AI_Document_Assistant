# 📚 Local AI Document Assistant (Offline RAG System)

A fully local Retrieval-Augmented Generation (RAG) system built with FastAPI that enables question answering over your own documents. The application uses hybrid retrieval, local LLMs through Ollama, and source-grounded responses with citations—without relying on any external or paid AI APIs.

---

## ✨ Features

- 📄 Document ingestion for **PDF, DOCX, TXT, MD, and CSV**
- 🔍 OCR support for scanned PDFs (optional)
- ⚡ Hybrid retrieval using **BM25 + Vector Search**
- 🎯 Cross-encoder re-ranking for improved retrieval accuracy
- 🤖 Local LLM-powered question answering via **Ollama**
- 📚 Source-grounded answers with passage-level citations
- ✅ Self-verification of generated responses
- 📂 Document library with metadata and ingestion history
- 🔄 Automatic document replacement on re-ingestion
- 🔎 Search and filter documents by name, type, and date
- 🗑️ Remove documents from the search index
- 📊 Live retrieval pipeline statistics and confidence metrics

---

## 🛠️ Tech Stack

### Backend

- Python
- FastAPI

### Retrieval

- BM25
- ChromaDB
- sentence-transformers
- Cross-Encoder Re-ranking

### AI

- Ollama (Local LLM)

### OCR

- Tesseract OCR

---

## ⚙️ Requirements

- Python 3.10+
- Ollama
- Tesseract OCR (optional, for scanned PDFs)

---

## 🚀 Installation

```bash
python -m venv venv

source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Install Ollama

Download and install Ollama:

https://ollama.com

Pull your preferred model:

```bash
ollama pull llama3.1:8b
```

Start the Ollama server:

```bash
ollama serve
```

### Optional OCR

Ubuntu

```bash
sudo apt install tesseract-ocr
```

macOS

```bash
brew install tesseract
```

---

## ▶️ Run the Application

```bash
uvicorn app.main:app --reload --port 8000
```

Open:

```
http://localhost:8000
```

---

## 📖 Usage

1. Upload one or more documents.
2. Documents are indexed automatically.
3. Ask questions in natural language.
4. View grounded answers with source citations.
5. Browse and manage documents from the Library.

### Batch Ingestion

```bash
curl -X POST http://localhost:8000/ingest/folder \
-H "Content-Type: application/json" \
-d '{"folder_path":"/path/to/documents"}'
```

---

## 📂 Project Structure

```
Local-AI-Document-Assistant/
├── app/
├── data/
├── models/
├── uploads/
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 🚧 Limitations

- Supports only a single user (no multi-user authentication).
- OCR accuracy depends on scan quality.
- Response quality depends on the selected local LLM.
- Performance varies based on available hardware.

---

## 🔮 Future Improvements

- Multi-user authentication
- Streaming responses
- Conversation memory
- Additional document formats
- GPU acceleration
- Docker deployment
- Evaluation dashboard
- Incremental indexing

---

## 👨‍💻 Author

**Priyanshu Ranjan**

---

## 📄 License

This project is licensed under the **MIT License**.

See the **LICENSE** file for more information.

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.
