import os
import json
import uuid
import shutil
import threading
import time
from typing import List
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# --- THƯ VIỆN AI (RAG + GEMINI) ---
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

app = FastAPI(title="Uni-Brain AI V3 - Gemini Edition")

# --- CẤU HÌNH CORS (Kết nối Netlify - Render) ---
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# --- KHỞI TẠO ĐƯỜNG DẪN ---
DB_PATH = "./chroma_db"
HISTORY_PATH = "./chat_histories"
SOURCE_PATH = "./SOURCE_DOCUMENTS"

for p in [DB_PATH, HISTORY_PATH, SOURCE_PATH]:
    os.makedirs(p, exist_ok=True)

# --- THIẾT LẬP BỘ NÃO GEMINI ---
# API Key của ông đã được kích hoạt tại đây
os.environ["GOOGLE_API_KEY"] = "AIzaSyCE9OLHFMK1QAIXB5kIaYbUdXGIBgXbyw4"

print("⏳ Đang khởi tạo Uni-Brain với Google Gemini...")
embedding_model = FastEmbedEmbeddings()
vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# Dùng bản 1.5 Flash để tốc độ nhanh nhất
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.1)
print("✅ Uni-Brain đã sẵn sàng phục vụ ông giáo!")

# --- TRANG CHỦ (Fix lỗi 404 - image_1441e4) ---
@app.get("/")
def read_root():
    return {
        "status": "online", 
        "message": "Uni-Brain Backend is Live with Gemini!", 
        "docs": "/docs"
    }

# --- QUẢN LÝ LỊCH SỬ (JSON) ---
def save_chat(session_id, messages, type="private"):
    file_path = f"{HISTORY_PATH}/{type}_{session_id}.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def load_chat(session_id, type="private"):
    file_path = f"{HISTORY_PATH}/{type}_{session_id}.json"
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

# --- API CHÍNH ---
class ChatRequest(BaseModel):
    session_id: str
    type: str
    question: str

@app.get("/sessions/{type}")
def get_sessions(type: str):
    files = [f for f in os.listdir(HISTORY_PATH) if f.startswith(f"{type}_")]
    return [f.replace(f"{type}_", "").replace(".json", "") for f in files]

@app.get("/history/{type}/{session_id}")
def get_history(type: str, session_id: str):
    return load_chat(session_id, type)

@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    history = load_chat(request.session_id, request.type)
    history.append({"role": "user", "text": request.question})
    
    try:
        # Tìm kiếm tài liệu RAG
        docs = retriever.invoke(request.question)
        context = "\n\n".join([d.page_content for d in docs]) if docs else ""
        sources = list(set([os.path.basename(d.metadata.get('source', 'Unknown')) for d in docs]))
        
        # Prompt thông minh
        prompt = (
            f"Bạn là Uni-Brain, trợ lý AI học tập.\n"
            f"Tài liệu tham khảo: {context}\n"
            f"Câu hỏi: {request.question}\n"
            f"Hãy trả lời dựa trên tài liệu hoặc kiến thức của bạn. Tiếng Việt:"
        )

        response = llm.invoke(prompt)
        history.append({"role": "bot", "text": response.content, "sources": sources})
        save_chat(request.session_id, history, request.type)
        return {"answer": response.content, "sources": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/new/{type}")
def new_session(type: str):
    new_id = str(uuid.uuid4())[:8]
    save_chat(new_id, [], type)
    return {"id": new_id}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)