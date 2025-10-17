# SIRA (Syria Insights & Response Assistant) 

A Retrieval-Augmented Generation (RAG) chatbot that analyzes and summarizes reports on recent developments in Syria. It combines **FastAPI**, **Streamlit**, and **Qdrant** to provide intelligent, source-cited answers based on uploaded PDF reports.

## 🏗️ Architecture

SIRA runs as a **Docker-Compose** stack with three core components:

* **FastAPI Backend** (`app/`) - Handles document ingestion, embeddings and RAG-based chat 
* **Streamlit Frontend** (`ui/`) - Chat interface for users   
* **Qdrant Vector Database** - Stores document embeddings for semantic search


```bash
final_project/
│
├── app/                    # FastAPI Backend
│   ├── main.py             
│   ├── requirements.txt    
│   └── Dockerfile          
│   └── my_documents/       # Folder containing PDF reports
│       └── *.pdf           
│
├── ui/                     # Streamlit Frontend
│   ├── app.py             
│   ├── requirements.txt  
│   └── Dockerfile        
│
├── qdrant_storage/         # Vector Database Storage
├── .env_sample             # Environment configuration
└── docker-compose.yaml     # Service orchestration
```

## ⚙️ Prerequisites

* Docker & Docker Compose
* Google API key (for Gemini and embeddings)

## 🚀 Quick Start

**1. Clone and Configure**
   ```bash
   git clone <repository-url>
   cd final_project
   cp .env_sample .env
   # Edit .env with your API keys:
   # GOOGLE_API_KEY=your_google_api_key_here
   ```

**2. Start Services**
   ```bash
   docker-compose up --build
   ```

**3. Ingest Documents**
* Go to: http://localhost:8000/docs
* Run the endpoint: `POST /v1/chat/ingest/documents` (The app reads all PDFs under `/app/my_documents`)
* Wait until ingestion completes — it may take a few minutes depending on file size.

**4. Start Chatting**
* Open: http://localhost:8501
* Ask questions and get source-cited, context-aware answers.

**5. Access Other Services**
* **FastAPI Backend**: http://localhost:8000
* **API Documentation**: http://localhost:8000/docs
* **Qdrant Dashboard**: http://localhost:6333/dashboard


## 🌟 Features 

* **PDF Ingestion** from `my_documents` 
* **Automatic text extraction** and **chunking**
* **Vector Embeddings** via Google text-embedding-004
* **RAG Q&A** with **Gemini 2.5 Flash**
* **Streaming, multilingual responses**
* **Source Citations** (document title + page)

## 🧩 API Overview

| Endpoint                    | Method | Description                                                                                               |
| --------------------------- | ------ | --------------------------------------------------------------------------------------------------------- |
| `/`                         | GET    | Root endpoint for basic connection test                                                                   |
| `/health`                   | GET    | Health check to verify Qdrant connection and collection status                                            |
| `/v1/chat/stream`           | POST   | Chat endpoint using RAG and Server-Sent Events (streaming responses)                                      |
| `/v1/chat/ingest/documents` | POST   | Reads all PDFs under `/app/my_documents`, extracts text, creates embeddings, and ingests them into Qdrant |


## 🛠️ Stack

| Layer          | Tools                                    |
| -------------- | ---------------------------------------- |
| **Backend**    | FastAPI, LangChain, Google Gemini, PyPDF |
| **Frontend**   | Streamlit, Requests, SSE                 |
| **Vector DB**  | Qdrant                                   |
| **Embeddings** | Google *text-embedding-004*              |
| **Deployment** | Docker Compose                           |

## 🧠 Troubleshooting

| Problem                 | Fix                                                 |
| ----------------------- | --------------------------------------------------- |
| Invalid API Key         | Check `.env` configuration                          |
| PDFs not loaded         | Ensure files are in `my_documents` before ingestion |
| Slow ingestion          | Large files → longer embedding generation           |
| Services not responding | Run `docker-compose ps` and check logs              |

```bash
docker-compose logs fastapi
docker-compose logs streamlit
docker-compose logs qdrant
```

## 💡 Usage Notes

* Always run **document ingestion** first via `/v1/chat/ingest/documents` before starting a chat.
* The app reads all PDFs from the `my_documents` folder inside the `app` directory.
* Ingestion time depends on file size — larger reports take longer.
* Once ingestion is complete, use the Streamlit interface at `http://localhost:8501` to chat.
* The chat interface retrieves context from the ingested reports and provides **source-cited answers**.
* Use `/health` endpoint to verify that Qdrant and FastAPI are running properly.

## 💬 Sample Questions

**Humanitarian Analysis:**
- What is the current humanitarian situation in Syria according to these reports?
- What are the main components of IFRC's Cross-Regional Framework regarding Syria?
- What are the key themes in recent OCHA Syria situation reports?

**Document Exploration:**
- What information do these reports contain about different regions in Syria?
- What are the main operational challenges mentioned in the documents?