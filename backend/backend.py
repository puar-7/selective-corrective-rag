from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel # for request body validation
import os
import uvicorn

# Import the agentic pipeline
from rag_pipeline import RAGPipeline

app = FastAPI(title="Agentic RAG API") # create instance of FastAPI

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # allow all origins
    allow_credentials=True, # allow credentials
    allow_methods=["*"], # allow all methods
    allow_headers=["*"],#auth security content etc
)

# Initialize the Graph Pipeline
rag = RAGPipeline()

os.makedirs("uploads", exist_ok=True)

class QueryRequest(BaseModel):
    question: str

#return JSON response for health check
@app.get("/")
async def root():
    return {"message": "Agentic RAG API is running", "status": "healthy"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        file_path = f"uploads/{file.filename}" # save to uploads directory
        with open(file_path, "wb") as f: #write binary for pdfs
            content = await file.read() #async read
            f.write(content)
        
        num_chunks = rag.add_document(file_path) # calls the RAGPipeline method to process and add document
        
        return {
            "message": "Document processed successfully",
            "filename": file.filename,
            "chunks_created": num_chunks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(request: QueryRequest):
    try:
        if not request.question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        # This now triggers the LangGraph workflow
        result = rag.query(request.question)
        
        return {
            "question": request.question,
            "answer": result["answer"],
            "local_sources": result["local_sources"],
            "web_sources": result["web_sources"]
        }
    except Exception as e: # need to be more precice in production but 500 okay for now
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear")
async def clear_database():
    try:
        rag.clear_database()
        return {"message": "Database cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)