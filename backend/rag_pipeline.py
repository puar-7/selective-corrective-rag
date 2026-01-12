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
from langchain_community.tools.tavily_search import TavilySearchResults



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

        if not os.getenv("TAVILY_API_KEY"):
            raise ValueError("TAVILY_API_KEY not found in .env file")

        # CHANGED: Reduced max_results from 5 to 3 to avoid overwhelming with web content
        self.web_search = TavilySearchResults(
            max_results=3
        )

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
        index_file = os.path.join(self.vector_store_path, "index.faiss")

        if os.path.exists(index_file): #obj 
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

    def retrieve_from_web(self, question: str):
        """
        Perform web search and normalize output
        CHANGED: Added content length limit to avoid context overflow
        """
        try:
            results = self.web_search.invoke(question)

            web_docs = []
            for res in results:
                # CHANGED: Limit content to 1500 chars to prevent overwhelming context
                content = res.get("content", "")[:1500]
                web_docs.append({
                    "content": content,
                    "metadata": {
                        "url": res.get("url", ""),
                        "title": res.get("title", ""),
                        "source": "web"
                    }
                })

            return web_docs
        except Exception as e:
            print(f"Web search error: {str(e)}")
            return []

    # -----------------------------------------------------

    def query(self, question: str) -> dict:
        """Query the RAG system"""

        if self.vectorstore is None:
            return {
                "answer": "Please upload a document first.",
                "local_sources": [],
                "web_sources": []
            }

        try:
            # FIXED: Retrieve from local documents with relevance filtering
            print("Retrieving from local documents...")
            
            # Get documents with similarity scores (lower score = better match for FAISS L2 distance)
            docs_and_scores = self.vectorstore.similarity_search_with_score(question, k=5)
            
            # ADDED: Filter out irrelevant documents using similarity threshold
            # Typical FAISS L2 distances: < 1.0 = very relevant, < 1.5 = relevant, > 1.5 = likely irrelevant
            local_docs = []
            relevance_threshold = 1.8  # Adjust based on your needs
            
            for doc, score in docs_and_scores:
                if score < relevance_threshold:
                    local_docs.append({
                        "content": doc.page_content,
                        "metadata": {
                            **doc.metadata,
                            "source": "local",
                            "relevance_score": float(score)  # Add score for debugging
                        }
                    })
            
            print(f"Found {len(local_docs)} relevant local documents (out of {len(docs_and_scores)} retrieved)")
            
            # FIXED: ALWAYS perform web search (not just as fallback)
            print("Retrieving from web...")
            web_docs = self.retrieve_from_web(question)

            # CHANGED: Build separate contexts with clear labels and separators
            local_context = ""
            if local_docs:
                local_context = "\n\n---\n\n".join([
                    f"Local Document {i+1}:\n{doc['content']}" 
                    for i, doc in enumerate(local_docs)
                ])
            else:
                # ADDED: Explicit message when no relevant local docs found
                local_context = "No relevant local documents found for this question."
            
            web_context = ""
            if web_docs:
                web_context = "\n\n---\n\n".join([
                    f"Web Source {i+1} ({doc['metadata'].get('url', 'N/A')}):\n{doc['content']}" 
                    for i, doc in enumerate(web_docs)
                ])
            else:
                web_context = "No web sources available."

            # FIXED: Enhanced prompt with explicit instructions to prevent hallucination
            prompt = f"""You are a helpful assistant. Answer the following question using the provided context.

CRITICAL INSTRUCTIONS:
1. If you see "No relevant local documents found" below, DO NOT invent or reference local documents - be honest that the answer comes from web sources
2. DO NOT make up document references like "Local Document 1" or "Local Document 5" unless they are explicitly provided above
3. If local documents ARE provided and relevant, prioritize them as the PRIMARY source
4. Use Web Sources when local documents are not available or to supplement
5. PARAPHRASE and integrate information in your own words - do NOT copy-paste
6. Be explicit and honest about which source you're using: "Based on web sources..." or "According to your uploaded document..."
7. If you cannot answer from the provided sources, say so clearly

LOCAL DOCUMENTS (PRIMARY SOURCE):
{local_context}

WEB SOURCES (SUPPLEMENTARY):
{web_context}

QUESTION: {question}

ANSWER (be honest about which sources you're actually using):"""

            # FIXED: Added better system message emphasizing honesty and preventing hallucination
            response = self.llm.invoke([
                ("system", "You are a helpful and honest assistant. Never invent or hallucinate document references. Only cite sources that are explicitly provided to you. Always paraphrase information in your own words rather than copying verbatim. Be clear about whether your answer comes from local documents or web sources."),
                ("user", prompt)
            ])

            return {
                "answer": response.content,
                "local_sources": local_docs,
                "web_sources": web_docs
            }

        except Exception as e:
            print(f"Query error: {str(e)}")
            return {
                "answer": f"Error: {str(e)}",
                "local_sources": [],
                "web_sources": []
            }

    # -----------------------------------------------------

    def clear_database(self):
        """Clear FAISS index"""
        if os.path.exists(self.vector_store_path):
            shutil.rmtree(self.vector_store_path) # recursively delete entire tree of dir

        self.vectorstore = None