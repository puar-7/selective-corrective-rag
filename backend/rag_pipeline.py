#Self-Reflective Agentic RAG Pipeline
#Answer using local first and if fail ---> web search
#check for hallucination and relevance
#retry once with web search if needed

import os
import shutil #delete directory
from pathlib import Path
from typing import List, TypedDict #typesafety for graph state

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
#splitting for overlapping chunks 
from langchain_text_splitters import RecursiveCharacterTextSplitter
#chat stype wrappers and embeddings
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
#websearch tool
from langchain_community.tools.tavily_search import TavilySearchResults
#std for metadata and document representation
from langchain_core.documents import Document

# ... existing imports ...
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever


import pickle # Needed to save the keyword index to disk

#for propmt construction and output parsing
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- LangGraph Imports ---
from langgraph.graph import END, StateGraph

# Load .env
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

# define everything our agent remembers in the graph state
class GraphState(TypedDict):
    """
    Represents the state of our graph with self-reflection capabilities.
    """
    question: str
    original_question: str  # Keep track of original query
    generation: str
    documents: List[Document]  # Local relevant docs
    web_sources: List[Document]  # Web results
    web_search_needed: str  # "Yes" or "No"
    web_search_done: bool  # Track if web search was already performed
    hallucination_check: str  # "pass" or "fail"
    answer_relevance: str  # "yes" or "no"
    retry_count: int  # Track retry attempts
    max_retries: int  # Maximum retry limit

class RAGPipeline:
    def __init__(self):
        print("Initializing Self-Reflective Agentic RAG Pipeline...")

        # 1. Validation
        if not os.getenv("TAVILY_API_KEY"):
            raise ValueError("TAVILY_API_KEY not found in .env file")
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not hf_token:
            raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in .env file")

        # 2. Setup Tools & Models
        self.web_search_tool = TavilySearchResults(max_results=3)
        
        #to embed documents
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Main LLM -- used for grading, generation, and reflection
        endpoint = HuggingFaceEndpoint(
            repo_id="meta-llama/Llama-3.2-3B-Instruct",
            huggingfacehub_api_token=hf_token,
            temperature=0,  # Deterministic for grading
            max_new_tokens=512,
        )
        self.llm = ChatHuggingFace(llm=endpoint)

        self.all_chunks = []  # Store all document chunks
        
        # Try to load existing chunks
        self.chunks_path = "./all_chunks.pkl"
        if os.path.exists(self.chunks_path):
            with open(self.chunks_path, "rb") as f:
                self.all_chunks = pickle.load(f)

        # 3. Vector Store Setup
        self.vector_store_path = "./faiss_index"
        self.bm25_path = "./bm25_index.pkl" # Path for keyword index
        index_file = os.path.join(self.vector_store_path, "index.faiss")
        
        if os.path.exists(index_file):
            print("Loading existing FAISS index...")
            self.vectorstore = FAISS.load_local(
                self.vector_store_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
        else:
            self.vectorstore = None

        if os.path.exists(self.bm25_path):
            with open(self.bm25_path, "rb") as f:
                self.bm25_retriever = pickle.load(f)
        else:
            self.bm25_retriever = None    

        # Create Ensemble (Hybrid) if both exist
        if self.vectorstore and self.bm25_retriever:
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[
                    self.bm25_retriever,
                    self.vectorstore.as_retriever(search_kwargs={"k": 3})
                ],
                weights=[0.4, 0.6] # 40% keyword, 60% semantic (adjust as needed)
            )
        else:
            self.ensemble_retriever = None    

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, chunk_overlap=300
        )

        

        # 4. Build the Graph (compiles it)
        self.app = self.build_graph()
        print("Self-Reflective Agentic Pipeline Initialized.")

    # ----------------------------------------------------------------------
    # GRAPH NODES
    # ---------------------------------------------------------------------
    #Each function below is a node in the graph
    #They take in the GraphState and return updated state

    # Retrieve most semantic relevant documents from vectorstore
    def retrieve(self, state: GraphState):
        """
        Node: Retrieve documents from vectorstore
        """
        print("---RETRIEVE FROM LOCAL---")
        question = state["question"]
        
        if self.ensemble_retriever is None:
            print("  ⚠️  No index available")
            return {
                "documents": [], 
                "question": question,
                "original_question": question
            }

        try: #cosine similarity performed
            documents = self.ensemble_retriever.invoke(question)
            print(f"  ✓ Retrieved {len(documents)} documents")
            return {
                "documents": documents, 
                "question": question,
                "original_question": question
            }
        except Exception as e:
            print(f"  ✗ Retrieval error: {e}")
            return {
                "documents": [], 
                "question": question,
                "original_question": question
            }

    #judges each retrieved document for relevance to the question
    # to help prevent the garbage in-garbage out problem
    # if bad --> web else generate
    def grade_documents(self, state: GraphState):
        """
        Node: Grade relevance of retrieved documents
        """
        print("---GRADE DOCUMENT RELEVANCE---")
        question = state["question"]
        documents = state["documents"]
        
        # Edge case: No documents retrieved
        if not documents:
            print("  ⚠️  No documents to grade - will need web search")
            return {
                "documents": [], 
                "web_search_needed": "Yes"
            }

        # Grade each document
        filtered_docs = []
        
        prompt = PromptTemplate(
            template="""You are a grader assessing relevance of a retrieved document to a user question. 
            
Here is the retrieved document:
{context} 

Here is the user question:
{question}

If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.
Provide a binary score 'yes' or 'no' to indicate whether the document is relevant.

Respond with only 'yes' or 'no'. No explanation needed.""",
            input_variables=["context", "question"],
        )
        # context - placeholder filled at runtime when chain.invoke()
        # chain is created -- > prompt formatted + sent to llm + output parsed as str
        chain = prompt | self.llm | StrOutputParser()

        #evaluate each document independently
        for idx, d in enumerate(documents):
            try: #synch call
                score = chain.invoke({
                    "question": question, 
                    "context": d.page_content[:1000]  # Limit context size
                })
                grade = score.strip().lower()#normalize
                
                if "yes" in grade:
                    print(f"  ✓ Doc {idx+1}: RELEVANT")
                    filtered_docs.append(d)
                else:
                    print(f"  ✗ Doc {idx+1}: NOT RELEVANT")
            except Exception as e:
                print(f"  ⚠️  Error grading doc {idx+1}: {e}")
                continue
        
        # Decision logic
        if len(filtered_docs) == 0:
            print("  → No relevant documents found - triggering web search")
            web_search_needed = "Yes"
        else:
            print(f"  → {len(filtered_docs)} relevant documents found")
            web_search_needed = "No"
            
        return {
            "documents": filtered_docs, 
            "web_search_needed": web_search_needed
        }

    def web_search(self, state: GraphState):
        """
        Node: Perform web search for supplementary information
        """
        print("---WEB SEARCH---")
        question = state["question"]
        #to check if web search already done to prevent duplicates
        web_search_done = state.get("web_search_done", False)
        
        # Edge case: Prevent duplicate web searches
        if web_search_done:
            print("  ⚠️  Web search already performed, skipping...")
            return {"web_search_done": True}
        
        try:#list of dict {'content':..., 'url':...}
            results = self.web_search_tool.invoke({"query": question})
            web_results = []
            
            for d in results:
                content = d.get("content", "")
                if content:  # Only add non-empty content
                    #converting to document format
                    web_results.append(Document(
                        page_content=content[:1000],  # Limit size
                        metadata={
                            "source": "web", 
                            "url": d.get("url", "Unknown URL")
                        }
                    ))
            
            print(f"  ✓ Found {len(web_results)} web results")
            return {
                "web_sources": web_results,
                "web_search_done": True
            }
            
        except Exception as e:
            print(f"  ✗ Web search failed: {e}")
            return {
                "web_sources": [],
                "web_search_done": True
            }

    # no decision here, always generate
    def generate(self, state: GraphState):
        """
        Node: Generate answer using available context
        """
        print("---GENERATE ANSWER---")
        question = state["question"]
        documents = state.get("documents", [])
        web_sources = state.get("web_sources", [])
        
        # Build context from all available sources
        context_parts = []
        
        # Document = {'page_content': ..., 'metadata': {...}}

        if documents:
            local_context = "\n\n".join([
                f"[Local Doc {i+1}]: {d.page_content}" 
                for i, d in enumerate(documents)
            ])
            context_parts.append(f"=== LOCAL DOCUMENTS ===\n{local_context}")
            print(f"  ✓ Using {len(documents)} local documents")
        
        if web_sources:
            web_context = "\n\n".join([
                f"[Web Source {i+1}]: {d.page_content}" 
                for i, d in enumerate(web_sources)
            ])
            context_parts.append(f"=== WEB SOURCES ===\n{web_context}")
            print(f"  ✓ Using {len(web_sources)} web sources")
        
        # Edge case: No context available
        if not context_parts:
            print("  ⚠️  No context available - generating from knowledge")
            context_str = "No relevant information found in documents or web search."
        else:
            context_str = "\n\n".join(context_parts)

        # Generation prompt
        prompt = f"""You are a helpful assistant. Use the following context to answer the question accurately.

Context:
{context_str}

Question: {question}

Provide a clear, concise answer based on the context. If the context doesn't contain enough information, acknowledge this limitation.

Answer:"""
        
        try:
            response = self.llm.invoke(prompt)
            answer = response.content.strip() #extract text
            print(f"  ✓ Generated answer ({len(answer)} chars)")
            return {"generation": answer}
        except Exception as e:
            print(f"  ✗ Generation error: {e}")
            return {"generation": f"Error generating answer: {str(e)}"}

    #self reflection node --- returns pass/fail

    def check_hallucination(self, state: GraphState):
        """
        Node: Check if generated answer is grounded in the provided context
        """
        print("---CHECK HALLUCINATION---")
        question = state["question"]
        documents = state.get("documents", [])
        web_sources = state.get("web_sources", [])
        generation = state["generation"]
        
        # Combine all sources for grounding check
        all_docs = documents + web_sources
        
        # Edge case: No sources to check against -- no grounding possible
        if not all_docs:
            print("  ⚠️  No sources to verify against - accepting answer")
            return {"hallucination_check": "pass"}
        
        context = "\n".join([d.page_content[:500] for d in all_docs])
        
        prompt = f"""You are a grader assessing whether an answer is grounded in the provided facts.

Facts from sources:
{context}

Generated Answer:
{generation}

Is the answer supported by and grounded in the facts? Consider:
- Does it make claims not in the sources?
- Does it contradict the sources?
- Does it add unsupported information?

Answer only 'yes' if grounded, 'no' if hallucinated. No explanation."""
        
        try:
            score = self.llm.invoke(prompt).content.strip().lower()
            
            if "yes" in score:
                print("  ✓ Answer is GROUNDED in sources")
                return {"hallucination_check": "pass"}
            else:
                print("  ✗ Answer may contain HALLUCINATIONS")
                return {"hallucination_check": "fail"}
        except Exception as e:
            print(f"  ⚠️  Hallucination check error: {e} - defaulting to pass")
            return {"hallucination_check": "pass"}

    def check_answer_relevance(self, state: GraphState):
        """
        Node: Check if answer actually addresses the question
        """
        print("---CHECK ANSWER RELEVANCE---")
        question = state["question"]
        generation = state["generation"]
        
        prompt = f"""You are a grader assessing whether an answer addresses the user's question.

Question:
{question}

Answer:
{generation}

Does the answer directly address the question asked? 
Answer only 'yes' or 'no'. No explanation."""
        
        try:
            score = self.llm.invoke(prompt).content.strip().lower()
            
            if "yes" in score:
                print("  ✓ Answer is RELEVANT to question")
                return {"answer_relevance": "yes"}
            else:
                print("  ✗ Answer is NOT RELEVANT to question")
                return {"answer_relevance": "no"}
        except Exception as e:
            print(f"  ⚠️  Relevance check error: {e} - defaulting to yes")
            return {"answer_relevance": "yes"}

    # ----------------------------------------------------------------------
    # CONDITIONAL EDGE FUNCTIONS
    # ----------------------------------------------------------------------

    def decide_to_generate(self, state):
        """
        Decide whether to search web or generate answer based on local docs
        """
        web_search_needed = state.get("web_search_needed", "No")
        
        if web_search_needed == "Yes":
            print("→ Routing to: WEB SEARCH")
            return "web_search"
        else:
            print("→ Routing to: GENERATE")
            return "generate"

    def decide_after_reflection(self, state):
        """
        Decide whether to retry or finish based on self-reflection
        """
        hallucination_check = state.get("hallucination_check", "pass")
        answer_relevance = state.get("answer_relevance", "yes")
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        web_search_done = state.get("web_search_done", False)
        
        # If answer passed all checks, we're done
        if hallucination_check == "pass" and answer_relevance == "yes":
            print("→ Routing to: END (answer passed all checks)")
            return "end"
        
        # If we've exhausted retries, accept current answer
        if retry_count >= max_retries:
            print(f"→ Routing to: END (max retries {max_retries} reached)")
            return "end"
        
        # If checks failed and we haven't tried web search yet, try that
        if not web_search_done:
            print("→ Routing to: WEB SEARCH (improving answer)")
            return "web_search_retry"
        
        # Otherwise, accept what we have
        print("→ Routing to: END (no more improvement options)")
        return "end"

    # ----------------------------------------------------------------------
    # GRAPH BUILDER
    # ----------------------------------------------------------------------

    def build_graph(self):
        workflow = StateGraph(GraphState)

        # Define nodes
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("grade_documents", self.grade_documents)
        workflow.add_node("web_search", self.web_search)
        workflow.add_node("generate", self.generate)
        workflow.add_node("check_hallucination", self.check_hallucination)
        workflow.add_node("check_answer_relevance", self.check_answer_relevance)

        # Build graph flow
        workflow.set_entry_point("retrieve")#start here
        workflow.add_edge("retrieve", "grade_documents")
        
        # Conditional: local docs sufficient OR need web search
        workflow.add_conditional_edges(
            "grade_documents",
            self.decide_to_generate,
            {
                "web_search": "web_search",
                "generate": "generate",
            },
        )
        
        # After web search, generate
        workflow.add_edge("web_search", "generate")
        
        # After generation, check for hallucinations
        workflow.add_edge("generate", "check_hallucination")
        
        # After hallucination check, check answer relevance
        workflow.add_edge("check_hallucination", "check_answer_relevance")
        
        # Self-reflection: decide if we need to retry or finish
        workflow.add_conditional_edges(
            "check_answer_relevance",
            self.decide_after_reflection,
            {
                "web_search_retry": "web_search",
                "end": END,
            },
        )

        return workflow.compile()

    # ----------------------------------------------------------------------
    # PUBLIC METHODS (Interface for Backend)
    # ----------------------------------------------------------------------

    def query(self, question: str) -> dict:
        """
        Runs the self-reflective agentic workflow.
        """

        #fresh state for each query
        inputs = {
            "question": question,
            "original_question": question,
            "web_search_needed": "No", #assumption until graded
            "web_search_done": False,
            "hallucination_check": "pass",
            "answer_relevance": "yes",
            "retry_count": 0,
            "max_retries": 1,  # Allow 1 retry with web search if needed
        }
        
        try:
            print(f"\n{'='*60}")
            print(f"QUERY: {question}")
            print(f"{'='*60}\n")
            
            # Run the graph
            final_state = self.app.invoke(inputs)
            
            # Format local sources to display in form os simple dicts
            local_docs_formatted = []
            if final_state.get("documents"):
                for doc in final_state["documents"]:
                    local_docs_formatted.append({
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    })
            
            # Format web sources into simple dicts to display
            web_docs_formatted = []
            if final_state.get("web_sources"):
                for doc in final_state["web_sources"]:
                    web_docs_formatted.append({
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    })
            
            print(f"\n{'='*60}")
            print(f"FINAL RESULT:")
            print(f"  - Local sources used: {len(local_docs_formatted)}")
            print(f"  - Web sources used: {len(web_docs_formatted)}")
            print(f"  - Hallucination check: {final_state.get('hallucination_check', 'N/A')}")
            print(f"  - Answer relevance: {final_state.get('answer_relevance', 'N/A')}")
            print(f"{'='*60}\n")

            return {
                "answer": final_state.get("generation", "No answer generated"),
                "local_sources": local_docs_formatted,
                "web_sources": web_docs_formatted
            }
            
        except Exception as e:
            print(f"✗ Graph execution error: {str(e)}")
            return {
                "answer": f"Error processing request: {str(e)}",
                "local_sources": [],
                "web_sources": []
            }

    def add_document(self, file_path: str) -> int:
        """
        Load, split, embed and store document
        """
        try:
            if file_path.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif file_path.endswith(".txt"):
                loader = TextLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_path}")

            documents = loader.load()
            chunks = self.text_splitter.split_documents(documents)

            # 1. Add to FAISS (semantic index)
            if self.vectorstore is None:
                self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
            else:
                self.vectorstore.add_documents(chunks)

            os.makedirs(self.vector_store_path, exist_ok=True)
            self.vectorstore.save_local(self.vector_store_path)

            # 2. Add to chunks list (for BM25)
            self.all_chunks.extend(chunks)
            
            # Save chunks list to disk
            with open(self.chunks_path, "wb") as f:
                pickle.dump(self.all_chunks, f)
            
            # 3. Rebuild BM25 with ALL documents
            self.bm25_retriever = BM25Retriever.from_documents(self.all_chunks)
            self.bm25_retriever.k = 3 # Retrieve top 3 keyword matches
            
            # Save BM25 to disk
            with open(self.bm25_path, "wb") as f:
                pickle.dump(self.bm25_retriever, f)

            # 4. Re-initialize Ensemble (Hybrid)
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[
                    self.bm25_retriever,
                    self.vectorstore.as_retriever(search_kwargs={"k": 3})
                ],
                weights=[0.4, 0.6] # 40% keyword, 60% semantic
            )

            print(f"✓ Added document to Hybrid Index: {file_path} ({len(chunks)} new chunks)")
            print(f"✓ Total chunks in index: {len(self.all_chunks)}")

            return len(chunks)
            
        except Exception as e:
            print(f"✗ Error adding document: {e}")
            raise

    def clear_database(self):
        """Clear FAISS index"""
        try:
            # Clear FAISS vector store
            if os.path.exists(self.vector_store_path):
                shutil.rmtree(self.vector_store_path)
            
            # Clear BM25 index
            if os.path.exists(self.bm25_path):
                os.remove(self.bm25_path)
            
            # Clear chunks list
            if os.path.exists(self.chunks_path):
                os.remove(self.chunks_path)
            
            # Reset in-memory references
            self.vectorstore = None
            self.bm25_retriever = None
            self.ensemble_retriever = None
            self.all_chunks = []
            
            print("✓ Database cleared successfully")
        except Exception as e:
            print(f"✗ Error clearing database: {e}")
            raise