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
            # FIXED: Retrieve from local documents WITHOUT relevance filtering
            print("Retrieving from local documents...")
            
            # CHANGED: Retrieve top 3 documents (reduced from 5 to avoid context overflow)
            # Let LLM judge relevance instead of using threshold
            docs_and_scores = self.vectorstore.similarity_search_with_score(question, k=3)
            
            # CHANGED: Keep ALL retrieved documents, no filtering
            local_docs = []
            for doc, score in docs_and_scores:
                local_docs.append({
                    "content": doc.page_content,
                    "metadata": {
                        **doc.metadata,
                        "source": "local",
                        "relevance_score": float(score)  # Keep score for debugging
                    }
                })
            
            print(f"Retrieved {len(local_docs)} local documents")
            
            # FIXED: ALWAYS perform web search for supplementary information
            print("Retrieving from web...")
            web_docs = self.retrieve_from_web(question)

            # CHANGED: Build context with proper chunk labeling (not separate "documents")
            local_context = ""
            if local_docs:
                # Get document title from first chunk's metadata for proper labeling
                doc_title = local_docs[0]['metadata'].get('title', 'Uploaded Document')
                local_context = f"Below are the top {len(local_docs)} most relevant sections from your uploaded document '{doc_title}'. They may or may not be directly relevant to the question - use your judgment:\n\n"
                local_context += "\n\n---\n\n".join([
                    f"Section {i+1} (Page {doc['metadata'].get('page', 'N/A')}):\n{doc['content']}" 
                    for i, doc in enumerate(local_docs)
                ])
            else:
                local_context = "No local documents are available in the database."
            
            web_context = ""
            if web_docs:
                web_context = "\n\n---\n\n".join([
                    f"Web Source {i+1} ({doc['metadata'].get('url', 'N/A')}):\n{doc['content']}" 
                    for i, doc in enumerate(web_docs)
                ])
            else:
                web_context = "No web sources available."

            # FIXED: Stronger prompt emphasizing honesty about irrelevant content
            prompt = f"""You are a helpful assistant. Answer the following question using the provided context.

CRITICAL RULE - READ CAREFULLY:
Only reference the local document if it ACTUALLY discusses the topic being asked about. Do NOT mention the local document unless it contains relevant information.

EVALUATION PROCESS:
1. Read the question carefully
2. Read the local document sections below
3. Ask yourself: "Does this document actually discuss this topic?" (Be honest!)
   - If YES (document discusses the topic) → Use local as PRIMARY source
   - If NO (document is about something else) → DO NOT mention the document at all

IF THE LOCAL SECTIONS ARE RELEVANT TO THE QUESTION:
- Start with: "According to your uploaded document..." or "Based on your document..."
- Base 80-90% of your answer on the local document
- Use web sources only for brief supplementary details (1-2 sentences max)
- The document should be your main source of truth

IF THE LOCAL SECTIONS ARE NOT RELEVANT (about a different topic entirely):
- Start with: "Your uploaded document doesn't contain information about this topic."
- Then provide a complete answer using ONLY web sources
- DO NOT try to connect the document to unrelated topics
- DO NOT say "Based on the document and web sources" when the document is irrelevant

EXAMPLE OF WHAT NOT TO DO:
❌ Question: "What is GSOC?" (when document is about LangGraph)
❌ Wrong: "Based on the provided document and web sources, GSOC is..."
✓ Correct: "Your uploaded document doesn't cover this topic. Based on web sources, GSOC is..."

ALWAYS:
- Be honest about source relevance
- Paraphrase in your own words
- Never force connections between unrelated topics

---

LOCAL DOCUMENT SECTIONS:
{local_context}

WEB SOURCES:
{web_context}

---

QUESTION: {question}

Provide a natural answer (remember: only mention the local document if it actually discusses this topic):"""

            # FIXED: Even stronger system message about honesty
            response = self.llm.invoke([
                ("system", "You are a helpful and brutally honest assistant. Your most important job is to determine if the local document actually discusses the topic being asked about. If the document is irrelevant or about a completely different topic, you MUST say so explicitly and NOT mention it in your answer. Only cite the local document when it genuinely contains relevant information. Never force connections between unrelated topics. When the document is relevant, use it as your primary source (80-90%). When irrelevant, use only web sources. Write naturally without step labels."),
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