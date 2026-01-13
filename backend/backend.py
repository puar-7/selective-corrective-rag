from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import uuid # for generating unique thread_ids
from rag_pipeline import RAGPipeline

app = FastAPI(title="Agentic RAG API")

# front -- 8501, Backend -- 8000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the new Agentic Pipeline
rag = RAGPipeline()
os.makedirs("uploads", exist_ok=True)

# --- Data Models ---
class ChatRequest(BaseModel):
    question: str
    thread_id: str = None # If None, we create a new conversation

class ApproveRequest(BaseModel):
    thread_id: str
    approved_answer: str

# --- Endpoints ---

@app.get("/")
async def root():
    return {"message": "Agentic RAG API is running", "status": "healthy"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process document (unchanged logic)"""
    try:
        file_path = f"uploads/{file.filename}"
        with open(file_path, "wb") as f: 
            content = await file.read()
            f.write(content) 
        
        num_chunks = rag.add_document(file_path)
        
        return {
            "message": "Document uploaded successfully",
            "filename": file.filename,
            "chunks_created": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def start_chat(request: ChatRequest):
    """
    STEP 1: Start the Agent
    - Agent runs tools -> Generates Draft
    - STOPS at 'Human Verification'
    - Returns Draft + Thread ID to frontend
    """
    try:
        if not request.question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        # Generate new ID if not provided (start of convo)
        t_id = request.thread_id or str(uuid.uuid4())
        
        # Run agent until interrupt
        draft_answer = rag.ask(request.question, t_id)
        
        return {
            "thread_id": t_id,
            "draft_answer": draft_answer,
            "status": "review_required" # Signal to UI to show editor
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/approve")
async def approve_response(request: ApproveRequest):
    """
    STEP 2: Human Approval
    - Receives edited/approved text
    - Resumes agent to finish the loop
    """
    try:
        result = rag.approve(request.thread_id, request.approved_answer)
        return {
            "status": "completed", 
            "final_answer": request.approved_answer,
            "system_message": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear")
async def clear_database():
    try:
        rag.clear_database()
        return {"message": "Database cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)