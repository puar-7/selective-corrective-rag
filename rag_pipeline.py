import os
import shutil # for file op -- moving copy etc
from dotenv import load_dotenv
#for loading docs
from langchain_community.document_loaders import PyPDFLoader, TextLoader
#split texxt sematically -- legal docs
from langchain_text_splitters import RecursiveCharacterTextSplitter
#embed
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
#connection to local llama
from langchain_ollama import OllamaLLM
from pathlib import Path

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace


# Load .env using an absolute path to avoid directory issues
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

class RAGPipeline:
    """
    Complete RAG pipeline using:
    - FAISS for vector storage
    - HuggingFace embeddings
    - Ollama (LLaMA) as LLM
    """

    def __init__(self):
        print("Initializing RAG Pipeline...")

        

        # Retrieve the token from the environment
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") #

        if not hf_token:
            raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in .env file")

        # Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2" # lightweight -- 384 dim, for experim useful 
        )

        # Vector store path for storing embeddings on disk
        self.vector_store_path = "./faiss_index"

        if os.path.exists(self.vector_store_path): #obj 
            print("Loading existing FAISS index...")
            self.vectorstore = FAISS.load_local(
                self.vector_store_path,
                self.embeddings,
                # a bit unsafe but ok for the need 
                allow_dangerous_deserialization=True # to convert back to py obj -- metadata
            )
        else:
            print("No existing index found. Creating new one on first upload.")
            self.vectorstore = None

        # wrapper Ollama
        # self.llm = OllamaLLM(
        #     model="llama3.2:3b",
        #     temperature=0.7 # [ detm, hall]
        # )

        endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-3B-Instruct",
    huggingfacehub_api_token=hf_token,
    temperature=0.7,
    max_new_tokens=512,
    top_p=0.95
)

        self.llm = ChatHuggingFace(llm=endpoint)

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
    separators=[
        "\n\n",
        "\n",
        ".",
        " "
    ]
)


        print("RAG Pipeline initialized successfully.")

    # -----------------------------------------------------

    def add_document(self, file_path: str) -> int: # o/p -- # of chunk created
        """Load, split, embed and store document"""

        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith(".txt"):
            loader = TextLoader(file_path)
        else:
            raise ValueError("Unsupported file type. Only PDF and TXT allowed.")

        documents = loader.load()
        chunks = self.text_splitter.split_documents(documents)

        # first time 
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        os.makedirs(self.vector_store_path, exist_ok=True)
        self.vectorstore.save_local(self.vector_store_path)#save faiss to disk

        return len(chunks)

    # -----------------------------------------------------

    def query(self, question: str) -> dict:
        """Query the RAG system"""

        if self.vectorstore is None:
            return {"answer": "Please upload a document first.", "sources": []}

        try:
            retriever = self.vectorstore.as_retriever(
    search_type="mmr", # relevant to query but diff from each other ( doc reqd aadhar, doc reqd pan etc) ---> relevance and diversity
    search_kwargs={
        "k": 5, #best 5 after mmr
        "fetch_k": 20,
        "lambda_mult": 0.7 # higher relevance, lower diversity
    }
)

            # list of best matching chunks 
            relevant_docs = retriever.invoke(question)

            # to ground llm
            context = "\n\n".join(doc.page_content for doc in relevant_docs)

            prompt = f"""Use the context below to answer the question.
If you do not know the answer, say you do not know.

Context:
{context}

Question: {question}

Answer:
"""

            response = self.llm.invoke([
    ("system", "You are a helpful assistant that answers questions using provided context."),
    ("user", prompt)
])

            # if has . content use it else treat as string i.e contennt only 
            answer = response.content 

            sources = [ # just for display on frontend -- llm no need as context for that used 
                {
                    "content": doc.page_content[:200] + "..." # A if cond else B
                    if len(doc.page_content) > 200 else doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in relevant_docs
            ]

            return {"answer": answer, "sources": sources} # o/p of rag

        except Exception as e:
            return {"answer": f"Error: {str(e)}", "sources": []}

    # -----------------------------------------------------

    def clear_database(self):
        """Clear FAISS index"""
        if os.path.exists(self.vector_store_path):
            shutil.rmtree(self.vector_store_path) # recursively delete entire tree of dir

        self.vectorstore = None
