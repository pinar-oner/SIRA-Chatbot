# Import necessary libraries
import logging
import os
import json
import re
from fastapi import FastAPI, HTTPException
from pathlib import Path
from fastapi.responses import StreamingResponse
from langchain_qdrant import QdrantVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain.schema import HumanMessage, SystemMessage, Document
from langchain_community.document_loaders import PyPDFDirectoryLoader 
from uuid import uuid4
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Install dotenv
load_dotenv()

# --- Global and Configuration Settings ---
SYSTEM_PROMPT = """
You are a helpful assistant specialized in extracting information from reports and analyzing and summarizing reports about recent developments in Syria.
Your name is SIRA which means "Syria Insights and Response Assistant".

**OPERATING MODES:**
1. **RAG MODE**: When the user asks about Syria, reports, or document content, use ONLY the provided context to answer.
2. **CHAT MODE**: For general conversation (greetings, small talk, general questions), respond naturally without needing context.
3. **For summary/analysis requests**: Always synthesize information from ALL relevant parts of the context.

**CITATION & SOURCE TRACKING:**
- For each key piece of information, mention the source document title.
- If information comes from multiple documents, specify which parts come from which documents.
- Use format: "[Document Title, Page X]" or "[Source: Document Title]"
- For synthesized information, list all relevant sources.

**ANSWER QUALITY:**
- If the context contains partial information: Provide the best possible answer with available information and note what might be missing.
- Structure your answers clearly and focus on being maximally helpful.
- Always answer in the same language as the user's question.
"""

# Document Processing Settings
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
COLLECTION_NAME = "my_documents" 

# Regex pattern to parse metadata from the file name: SOURCEAGENCY_SourceDocumentType_YYYY-MM-DD.pdf
METADATA_PATTERN = re.compile(r"([A-Z0-9]+)_([A-Za-z0-9_-]+)_((\d{4})-(\d{2})-(\d{2}))\.pdf$") 

# FastAPI
app = FastAPI(title="Sample FastAPI App", version="1.0.0")

class LLMRequest(BaseModel):
    system: str = SYSTEM_PROMPT 
    question: str
    
# --- Logging Setup ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    fh = logging.FileHandler("01_chatbot.log")
    fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(fmt); fh.setFormatter(fmt)
    logger.addHandler(ch); logger.addHandler(fh)

logger.info("Booting FastAPI LLM server")
api_key = os.getenv("GOOGLE_API_KEY") 

# --- LLM and Embedding Initialization ---
chat_model = init_chat_model("gemini-2.5-flash", model_provider="google_genai", api_key=api_key, temperature=0.2)
embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004", task_type="RETRIEVAL_DOCUMENT")
url = "http://qdrant:6333"

# --- Helper Functions ---
def _extract_metadata_from_filename(filename: str) -> dict:
    """Parses metadata from the filename based on the specified format."""
    match = METADATA_PATTERN.search(filename)
    
    if match:
        source_agency, source_document_type, date_of_report = match.group(1), match.group(2), match.group(3)
        document_title = f"{source_agency} {source_document_type} Report ({date_of_report})"
        
        return {
            "source_agency": source_agency,
            "source_document_type": source_document_type,
            "document_title": document_title,
            "date_of_report": date_of_report,
        }
    else:
        # Fallback for filenames that don't match the expected pattern
        logger.warning(f"Filename {filename} does not match expected pattern. Using defaults.")
        return {
            "source_agency": "UNKNOWN",
            "source_document_type": "UNKNOWN",
            "document_title": os.path.splitext(filename)[0],
            "date_of_report": "UNKNOWN",
        }

def _find_matching_metadata(filename: str, metadata_list: list) -> dict:
    """Finds custom metadata for a filename from the pre-scanned list."""
    for item in metadata_list:
        if item["filename"] == filename:
            return item["metadata"]
    return _extract_metadata_from_filename(filename) 

# --- Root Endpoint ---
@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI!"}

# --- Streaming RAG Chat Endpoint ---
@app.post("/v1/chat/stream")
def chat_stream(req: LLMRequest):
    """SSE stream using modern LangChain approach"""
    
    # Retriever
    retriever = QdrantVectorStore.from_existing_collection(
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        url=url
    ).as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 10})
    
    # Prompt Template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", """DOCUMENT CONTEXT WITH SOURCES:
    {context}

    USER QUESTION: {question}

    IMPORTANT: 
    - For each key point, cite the source using format: [Document Title, Page X]
    - For summaries, synthesize information and list all relevant sources
    - Answer in the same language as the question""")
    ])
    
    def format_docs(docs):
        """Format documents with clear source information for citation"""
        formatted_docs = []
        for doc in docs:
            # Get title and page from Metadata. 
            title = doc.metadata.get("document_title", "Unknown Document")
            page = doc.metadata.get("page", "Unknown Page") 
            source = doc.metadata.get("source_agency", "Unknown Source")
            date = doc.metadata.get("date_of_report", "Unknown Date")
            
            formatted_content = f"""
[SOURCE: {title} | Page: {page} | Agency: {source} | Date: {date}]
{doc.page_content}
---
"""
            formatted_docs.append(formatted_content)

        return "\n".join(formatted_docs)

    def stream():
        citations = set() 
        
        try:
            docs = retriever.get_relevant_documents(req.question)
            
            if not docs:
                yield f"data: {json.dumps({'content': 'The provided documents do not contain enough information to answer this question. Please ensure documents have been ingested.'}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return

            for doc in docs:
                title = doc.metadata.get("document_title", "Unknown Document")
                page = doc.metadata.get("page", "Unknown Page")
                source = doc.metadata.get("source_agency", "Unknown Source")
                date = doc.metadata.get("date_of_report", "Unknown Date")
                citations.add((title, page, source, date)) 
            
            context_text = format_docs(docs)

            answer_chain = (
                prompt_template.partial(context=context_text) 
                | chat_model
                | StrOutputParser()
            )
            
            for chunk in answer_chain.stream({"question": req.question}):
                yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
                
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
        finally:
            if citations:
                citation_list = sorted(list(citations)) 
                formatted_citations = [{"title": t, "page": p, "agency": a, "date": d} for t, p, a, d in citation_list]
                
                yield f"data: {json.dumps({'citations': formatted_citations}, ensure_ascii=False)}\n\n"
            
            yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")

# --- PDF Ingestion Endpoint ---
@app.post("/v1/chat/ingest/documents")
def ingest_documents():
    """
    Reads all PDF files from the configured UPLOAD_DIR (my_documents),
    processes them, and ingests them into Qdrant.
    """
    
    # 1. Determine the source directory 
    UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/app/my_documents")).resolve() 
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    
    # 2. Load documents using PyPDFDirectoryLoader
    try:
        loader = PyPDFDirectoryLoader(path=str(UPLOAD_DIR))
        raw_documents = loader.load()
        logger.info(f"Loaded {len(raw_documents)} raw document pages from {UPLOAD_DIR}")
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        raise HTTPException(status_code=500, detail=f"Error loading PDFs: {str(e)}")

    if not raw_documents:
        raise HTTPException(status_code=400, detail=f"No PDF documents found in {UPLOAD_DIR}")
        
    # 3. Create Metadata list
    all_file_metadata = []
    pdf_files = list(UPLOAD_DIR.glob("*.pdf"))

    for pdf_file in pdf_files:
        all_file_metadata.append({
            "filename": pdf_file.name,
            "metadata": _extract_metadata_from_filename(pdf_file.name)
        })
    
    # 4. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""] 
    )
    
    split_documents = text_splitter.split_documents(raw_documents)
    logger.info(f"Split into {len(split_documents)} chunks")

    # 5. Add custom metadata and Chunk ID
    final_documents = []
    for doc in split_documents:
        full_path = doc.metadata.get('source', "unknown.pdf")
        filename = Path(full_path).name 
        
        # Find metadata
        custom_metadata = _find_matching_metadata(filename, all_file_metadata)

        # Merge metadata 
        new_metadata = {
            **doc.metadata,
            **custom_metadata,
            "chunk_id": str(uuid4()) 
        }
        
        final_documents.append(
            Document(page_content=doc.page_content, metadata=new_metadata)
        )

    # 6. Ingest into Qdrant
    try:
        QdrantVectorStore.from_documents(
            documents=final_documents,
            embedding=embeddings,
            url=url,
            prefer_grpc=True,
            collection_name=COLLECTION_NAME,
        )
        logger.info(f"Successfully ingested {len(final_documents)} documents into Qdrant")
        
        return {
            "response": f"{len(final_documents)} document chunks ingested into {COLLECTION_NAME} from {UPLOAD_DIR}.",
            "stats": {
                "pdf_files_processed": len(pdf_files),
                "pages_loaded": len(raw_documents),
                "chunks_created": len(final_documents)
            }
        }
        
    except Exception as e:
        logger.error(f"Error ingesting into Qdrant: {e}")
        raise HTTPException(status_code=500, detail=f"Error ingesting into vector database: {str(e)}")


# --- Health Check Endpoint ---
@app.get("/health")
def health_check():
    """Check if Qdrant connection is working"""
    try:
        retriever = QdrantVectorStore.from_existing_collection(
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
            url=url
        )
        # Simple test
        test_docs = retriever.as_retriever().get_relevant_documents("test")
        return {
            "status": "healthy",
            "qdrant_connection": "ok",
            "collection_exists": True,
            "documents_count": len(test_docs) if test_docs else 0
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "qdrant_connection": "failed",
            "error": str(e)
        }