import os
import sys
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.llms import Ollama
# Import Callback từ nhà mới
from langchain_core.callbacks import StreamingStdOutCallbackHandler

DB_PATH = "./chroma_db"

def start_chat():
    # Xóa màn hình
    os.system('cls' if os.name == 'nt' else 'clear')
    
    print("-------------------------------------------------")
    print("🤖 Uni-Brain AI (Chế độ Turbo Streaming - Final Fix)...")
    print("⏳ Đang nạp động cơ Llama 3...")
    
    # 1. Load Database
    embedding_model = FastEmbedEmbeddings()
    vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    # 2. Cấu hình AI (SỬA LỖI TẠI ĐÂY)
    # Thay vì dùng callback_manager, ta dùng tham số 'callbacks' (là 1 danh sách)
    llm = Ollama(
        model="llama3", 
        temperature=0.1,
        callbacks=[StreamingStdOutCallbackHandler()] 
    )

    print("✅ ĐÃ SẴN SÀNG! (Gõ 'exit' để thoát)")
    print("-------------------------------------------------")
    
    while True:
        try:
            query = input("\n🧑 Bạn hỏi: ")
            
            if query.lower() in ["exit", "quit", "thoát", "bye"]:
                break
            if not query.strip():
                continue
                
            print("🔍 Đang tra cứu...", end="\r")
            
            # Bước 1: Tìm kiếm tài liệu
            retrieved_docs = retriever.invoke(query)
            
            if not retrieved_docs:
                print("\n🤖 Uni-Brain: Không tìm thấy thông tin trong giáo trình.")
                continue
                
            # Bước 2: Ghép prompt
            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            final_prompt = f"""
            Dựa vào tài liệu sau, trả lời câu hỏi bằng Tiếng Việt:
            {context_text}
            
            Câu hỏi: {query}
            Trả lời:
            """
            
            print(f"\n🚀 Uni-Brain trả lời: \n")
            
            # Bước 3: Gọi AI
            llm.invoke(final_prompt)
            
            # In nguồn tham khảo
            print("\n\n   --- [Nguồn tham khảo] ---")
            seen = set()
            for doc in retrieved_docs:
                src = os.path.basename(doc.metadata.get('source', 'Unknown'))
                if src not in seen:
                    print(f"   📄 {src}")
                    seen.add(src)
            print("   -------------------------")
            
        except KeyboardInterrupt:
            print("\n\n🛑 Đã dừng.")
            continue
        except Exception as e:
            print(f"\n❌ Lỗi: {e}")

if __name__ == "__main__":
    start_chat()