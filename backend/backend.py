# to create web server, streaming using async, file input indication 
from fastapi import FastAPI, UploadFile, File, HTTPException

# front -- 8501,  Backend -- 8000  (to make same origin)
from fastapi.middleware.cors import CORSMiddleware

# validation json to py obj
from pydantic import BaseModel
from typing import List

import os
from rag_pipeline import RAGPipeline

# obj 
app = FastAPI(title="Simple RAG API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # for all since no production
    allow_credentials=True,
    allow_methods=["*"], #any http method 
    allow_headers=["*"], #not reqd but for auth if needed 
)

# load embedding, faiss, llm and splitting 
rag = RAGPipeline()


os.makedirs("uploads", exist_ok=True) #no excep if exists


# validation in json
class QueryRequest(BaseModel):
    question: str


# just for debugging to see if back even running 
@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "RAG API is running", "status": "healthy"}


@app.post("/upload")            # for large file streaming not all at once --> effi
async def upload_document(file: UploadFile = File(...)): # bcoz asgi vs wsgi
    """
    Upload and process a document
    Steps:
    1. Save uploaded file
    2. Load and split document using LangChain
    3. Create embeddings and store in faiss
    """
    try:
        # Save file temporarily
        file_path = f"uploads/{file.filename}"
        with open(file_path, "wb") as f: # wb --> good for pdf
            content = await file.read() #--> to read all uploaded file into mem once (raw bytes)
            f.write(content) 
        
        # Process document with LangChain
        num_chunks = rag.add_document(file_path)
        # basically doc loader,
        # spitter - overlap,
        # embedding , 
        # vector store

        # so frontend can verify 
        return {
            "message": "Document uploaded successfully",
            "filename": file.filename,
            "chunks_created": num_chunks
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/query")
async def query_documents(request: QueryRequest):
    """
    Query the RAG system
    Steps:
    1. Embed the question
    2. Retrieve relevant chunks from faiss
    3. Send chunks + question to LLaMA via LangChain
    4. Return generated answer
    """
    try:
        if not request.question: # to prevent emptty embedding --> client error
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        # embed ques,  simi search, retrieve top k chunk, construct prompt , llm call
        result = rag.query(request.question)
        
        return {
            "question": request.question,
            "answer": result["answer"],
            "local_sources": result["local_sources"] # for hallucination debug
            ,"web_sources": result["web_sources"]
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/clear")
async def clear_database():
    """Clear all documents from the vector database"""
    try:
        rag.clear_database()
        return {"message": "Database cleared successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(app, host="0.0.0.0", port=8000)