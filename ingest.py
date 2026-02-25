import os
# Import đủ bộ công cụ cho các loại file
from langchain_community.document_loaders import (
    PyPDFLoader, 
    Docx2txtLoader, 
    UnstructuredPowerPointLoader, 
    UnstructuredExcelLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

# CẤU HÌNH ĐƯỜNG DẪN
DATA_PATH = "../data" 
DB_PATH = "./chroma_db"

def create_vector_db():
    print("🚀 Đang khởi tạo quá trình nạp dữ liệu ĐA NĂNG (All-in-One)...")

    if not os.path.exists(DATA_PATH):
        print(f"❌ Lỗi: Không tìm thấy thư mục {DATA_PATH}")
        return

    # Lấy danh sách tất cả file trong folder
    all_files = os.listdir(DATA_PATH)
    if not all_files:
        print("❌ Thư mục data trống trơn! Hãy bỏ file vào.")
        return

    documents = []
    print(f"📂 Tìm thấy {len(all_files)} file trong thư mục data.")

    # Vòng lặp quét từng file
    for file in all_files:
        file_path = os.path.join(DATA_PATH, file)
        loader = None
        
        # --- BỘ LỌC ĐUÔI FILE ---
        if file.lower().endswith('.pdf'):
            print(f"📄 Đang xử lý PDF: {file}...")
            loader = PyPDFLoader(file_path)
            
        elif file.lower().endswith('.docx') or file.lower().endswith('.doc'):
            print(f"📝 Đang xử lý Word: {file}...")
            loader = Docx2txtLoader(file_path)
            
        elif file.lower().endswith('.pptx') or file.lower().endswith('.ppt'):
            print(f"📊 Đang xử lý PowerPoint: {file}...")
            loader = UnstructuredPowerPointLoader(file_path)
            
        elif file.lower().endswith('.xlsx') or file.lower().endswith('.xls'):
            print(f"📈 Đang xử lý Excel: {file}...")
            loader = UnstructuredExcelLoader(file_path)
            
        else:
            print(f"⚠️ Bỏ qua file lạ (không hỗ trợ): {file}")
            continue

        # --- TIẾN HÀNH ĐỌC ---
        try:
            if loader:
                docs = loader.load()
                documents.extend(docs)
                print(f"   -> Đọc thành công {len(docs)} trang/slide.")
        except Exception as e:
            print(f"❌ Lỗi khi đọc file {file}: {e}")

    if not documents:
        print("❌ Không đọc được dữ liệu nào cả. Kiểm tra lại file của ông nha.")
        return

    print(f"\n✅ TỔNG KẾT: Đã thu thập được {len(documents)} trang tài liệu từ các file.")

    # 3. Cắt nhỏ văn bản (Chunking)
    print("✂️  Đang cắt nhỏ văn bản để AI dễ đọc...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   -> Đã chia thành {len(chunks)} đoạn nhỏ.")

    # 4. Lưu vào Vector DB
    print("💾 Đang lưu vào não bộ (ChromaDB)... Chờ xíu nhé!")
    
    embedding_model = FastEmbedEmbeddings()
    
    # Lưu ý: Nếu database cũ đã có, lệnh này sẽ update thêm vào
    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_PATH
    )
    
    print(f"🎉 XONG RỒI! Mọi kiến thức đã được nạp vào {DB_PATH}")

if __name__ == "__main__":
    create_vector_db()