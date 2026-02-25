import os
import json
import uuid
import shutil
import threading
import time
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.llms import Ollama
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

app = FastAPI(title="Uni-Brain AI V3")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# --- CẤU HÌNH ---
DB_PATH = "./chroma_db"
DATA_PATH = "./data"
SOURCE_PATH = "./SOURCE_DOCUMENTS"
HISTORY_PATH = "./chat_histories"  # Nơi lưu các đoạn chat

os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(SOURCE_PATH, exist_ok=True)
os.makedirs(HISTORY_PATH, exist_ok=True)

print("⏳ Đang nạp AI...")
embedding_model = FastEmbedEmbeddings()
vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})
llm = Ollama(model="llama3.1", temperature=0.1)
print("✅ Server AI đã sẵn sàng!")

# --- HÀM QUẢN LÝ LỊCH SỬ CHAT (FILE JSON) ---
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

def list_chats(type="private"):
    files = [f for f in os.listdir(HISTORY_PATH) if f.startswith(f"{type}_")]
    # Sắp xếp theo thời gian mới nhất
    files.sort(key=lambda x: os.path.getmtime(os.path.join(HISTORY_PATH, x)), reverse=True)
    return [f.replace(f"{type}_", "").replace(".json", "") for f in files]

# --- HÀM HỌC FILE ---
def process_file(file_path):
    try:
        filename = os.path.basename(file_path)
        existing = vector_db.get(where={"source": filename})
        if len(existing['ids']) > 0: return False

        print(f"👀 Đang học: {filename}...")
        documents = []
        if filename.endswith(".pdf"): loader = PyPDFLoader(file_path)
        elif filename.endswith(".pptx"): loader = UnstructuredPowerPointLoader(file_path)
        elif filename.endswith(".docx"): loader = Docx2txtLoader(file_path)
        else: return False
        
        if documents:
            documents.extend(loader.load())
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_documents(documents)
            for chunk in chunks: chunk.metadata['source'] = filename
            vector_db.add_documents(chunks)
            print(f"✅ Đã học xong: {filename}")
            return True
    except Exception as e:
        print(f"❌ Lỗi file {file_path}: {e}")
        return False

def watch_folder():
    while True:
        for root, dirs, files in os.walk(SOURCE_PATH):
            for file in files:
                if file.endswith(('.pdf', '.docx', '.pptx')):
                    process_file(os.path.join(root, file))
        time.sleep(5)
threading.Thread(target=watch_folder, daemon=True).start()

# --- API ---
class ChatRequest(BaseModel):
    session_id: str
    type: str  # 'private' hoặc 'group'
    question: str

@app.get("/sessions/{type}")
def get_sessions(type: str):
    return list_chats(type)

@app.get("/history/{type}/{session_id}")
def get_history(type: str, session_id: str):
    return load_chat(session_id, type)

# --- SỬA ĐOẠN NÀY TRONG backend/main.py ---

# --- Thay thế toàn bộ hàm chat_endpoint cũ bằng hàm này ---

@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    # 1. Load lịch sử cũ
    history = load_chat(request.session_id, request.type)
    
    # 2. Thêm câu hỏi mới
    history.append({"role": "user", "text": request.question, "sources": []})
    
    # 3. AI xử lý thông minh
    try:
        # Bước A: Luôn luôn tìm trong tài liệu trước
        retrieved_docs = retriever.invoke(request.question)
        context_text = ""
        sources = []
        
        if retrieved_docs:
            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            # Lọc nguồn (để hiển thị bên frontend)
            sources = list(set([os.path.basename(doc.metadata.get('source', 'Unknown')) for doc in retrieved_docs]))
        
        # Bước B: Câu lệnh "Thần thánh" (Hybrid Prompt)
        # Ép nó dùng kiến thức ngoài nếu tài liệu không đủ
        final_prompt = (
            f"Bạn là Uni-Brain, trợ lý AI thông minh.\n"
            f"Dưới đây là tài liệu tham khảo:\n---\n{context_text}\n---\n"
            f"Câu hỏi: {request.question}\n\n"
            f"HƯỚNG DẪN TRẢ LỜI:\n"
            f"1. Ưu tiên tìm câu trả lời trong tài liệu tham khảo ở trên.\n"
            f"2. Quan trọng: Nếu tài liệu KHÔNG chứa thông tin (ví dụ hỏi về Ronaldo, thời tiết, lịch sử...), "
            f"hãy TỰ ĐỘNG dùng kiến thức của bạn để trả lời chính xác câu hỏi đó.\n"
            f"3. Đừng bao giờ nói 'Tôi xin lỗi' hay 'Không tìm thấy' nếu bạn biết câu trả lời."
            f"Trả lời bằng Tiếng Việt:"
        )

        # Gửi cho AI
        answer = llm.invoke(final_prompt)
        
        # Lưu vào lịch sử
        history.append({"role": "bot", "text": answer, "sources": sources})
        save_chat(request.session_id, history, request.type)
        
        return {"answer": answer, "sources": sources}
        
    except Exception as e:
        print(f"Lỗi: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    count = 0
    for file in files:
        path = f"{DATA_PATH}/{file.filename}"
        with open(path, "wb") as b: shutil.copyfileobj(file.file, b)
        if process_file(path): count += 1
    return {"message": f"Đã học {count} file mới."}

# Tạo Session mới
@app.post("/new/{type}")
def new_session(type: str):
    new_id = str(uuid.uuid4())[:8] # Tạo ID ngẫu nhiên ngắn
    save_chat(new_id, [], type)
    return {"id": new_id}
# ... (Giữ nguyên code cũ ở trên) ...

class RenameRequest(BaseModel):
    type: str
    old_id: str
    new_name: str

# --- API ĐỔI TÊN ĐOẠN CHAT ---
@app.post("/rename")
def rename_session(req: RenameRequest):
    try:
        # Làm sạch tên mới (bỏ ký tự đặc biệt, thay khoảng trắng bằng gạch dưới)
        clean_name = "".join([c if c.isalnum() else "_" for c in req.new_name])
        
        old_path = f"{HISTORY_PATH}/{req.type}_{req.old_id}.json"
        new_path = f"{HISTORY_PATH}/{req.type}_{clean_name}.json"
        
        if not os.path.exists(old_path):
            raise HTTPException(status_code=404, detail="Không tìm thấy file cũ")
        
        if os.path.exists(new_path):
            raise HTTPException(status_code=400, detail="Tên này đã tồn tại rồi!")
            
        os.rename(old_path, new_path)
        return {"status": "success", "new_id": clean_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- API XÓA ĐOẠN CHAT ---
@app.delete("/delete/{type}/{session_id}")
def delete_session(type: str, session_id: str):
    try:
        file_path = f"{HISTORY_PATH}/{type}_{session_id}.json"
        if os.path.exists(file_path):
            os.remove(file_path)
            return {"status": "deleted"}
        raise HTTPException(status_code=404, detail="File không tồn tại")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ... (Đoạn mount frontend giữ nguyên ở cuối) ...

frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")