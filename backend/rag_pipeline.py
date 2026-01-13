import os
import shutil # for file op -- moving copy etc
from pathlib import Path
from dotenv import load_dotenv

# --- LangChain / Document Processing ---
from langchain_community.document_loaders import PyPDFLoader, TextLoader
# split text semantically -- legal docs
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --- LLM & Tools ---
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.tools.tavily_search import TavilySearchResults # web search
from langchain_core.tools import tool # decorator to make tools for agent

# --- LangGraph (The Agent Architecture) ---
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver # to save state for "pause/resume"
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from typing import Annotated, TypedDict

# Load .env
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

# Define the State of our graph (it's just a list of messages)
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

class RAGPipeline:
    """
    Agentic RAG pipeline using LangGraph:
    - Routes queries to Web or Local tools automatically
    - Includes a "Human Verifier" interrupt step
    """

    def __init__(self):
        print("Initializing Agentic RAG Pipeline...")
        self._check_env_vars()

        # 1. Setup Embeddings & Vector Store
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2" # lightweight
        )
        self.vector_store_path = "./faiss_index"
        self.load_vectorstore()

        # 2. Setup LLM
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        endpoint = HuggingFaceEndpoint(
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            huggingfacehub_api_token=hf_token,
            temperature=0.3, # randomness
            max_new_tokens=512,
        )
        self.llm = ChatHuggingFace(llm=endpoint)

        # 3. Build the Agent Graph
        self.graph = self.build_graph()
        print("Agent & Graph initialized successfully.")

    def _check_env_vars(self):
        if not os.getenv("TAVILY_API_KEY"): raise ValueError("Missing TAVILY_API_KEY")
        if not os.getenv("HUGGINGFACEHUB_API_TOKEN"): raise ValueError("Missing HUGGINGFACEHUB_API_TOKEN")

    def load_vectorstore(self):
        """Load existing FAISS index if available"""
        if os.path.exists(os.path.join(self.vector_store_path, "index.faiss")):
            print("Loading existing FAISS index...")
            self.vectorstore = FAISS.load_local(
                self.vector_store_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
        else:
            print("No existing index found.")
            self.vectorstore = None

    # -----------------------------------------------------
    # NEW: Tool Definitions (The "Hands" of the Agent)
    # -----------------------------------------------------
    def get_tools(self):
        
        @tool
        def search_local_documents(query: str):
            """
            Use this tool to find information inside the user's uploaded PDF or TXT files.
            ALWAYS use this if the user asks about "my document", "the file", "this agreement", 
            or specific details that would be in their private data.
            """
            if self.vectorstore is None:
                return "No documents uploaded yet."
            
            # Retrieve top 3 chunks
            docs = self.vectorstore.similarity_search(query, k=3)
            return "\n\n".join([d.page_content for d in docs])

        @tool
        def search_web(query: str):
            """
            Use this tool to find general knowledge, current events, news, or external facts 
            that are NOT in the uploaded documents.
            """
            search = TavilySearchResults(max_results=3)
            return search.invoke(query)
            
        return [search_local_documents, search_web]

    # -----------------------------------------------------
    # NEW: Graph Construction (The "Brain" & Flow)
    # -----------------------------------------------------
    def build_graph(self):
        tools = self.get_tools()
        # Bind tools to LLM so it knows they exist
        llm_with_tools = self.llm.bind_tools(tools)

        # Node 1: The Agent (Reasoning)
        def agent_node(state: AgentState):
            # Agent decides: Call tool? Or write final answer?
            return {"messages": [llm_with_tools.invoke(state["messages"])]}
        
        # Node 2: Human Review (Placeholder for Interrupt)
        def human_review_node(state: AgentState):
            pass # Does nothing, just a stopping point

        # Initialize Graph
        workflow = StateGraph(AgentState)
        
        # Add Nodes
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", ToolNode(tools)) # Built-in node to run tools
        workflow.add_node("human_review", human_review_node)

        # Define Edges (The Logic Flow)
        workflow.add_edge(START, "agent")
        
        # Conditional Edge:
        # If agent generates a tool call -> Go to "tools"
        # If agent generates plain text (an answer) -> Go to "human_review"
        workflow.add_conditional_edges(
            "agent",
            tools_condition,
            {"tools": "tools", "__end__": "human_review"}
        )
        
        workflow.add_edge("tools", "agent") # Tools always report back to Agent
        workflow.add_edge("human_review", END) # After review, we are done

        # Compile with Persistence (Memory)
        # This is CRITICAL for pausing and waiting for user input
        return workflow.compile(
            checkpointer=MemorySaver(),
            interrupt_before=["human_review"] # STOP execution before entering this node
        )

    # -----------------------------------------------------
    # NEW: Interaction Methods
    # -----------------------------------------------------
    
    def ask(self, question: str, thread_id: str):
        """Start the graph and run until the Human Verification step."""
        config = {"configurable": {"thread_id": thread_id}}
        
        # Trigger the graph with the user's question
        # It will run until it hits 'interrupt_before=["human_review"]'
        for event in self.graph.stream({"messages": [HumanMessage(content=question)]}, config):
            pass 
        
        # Get the current state (The "Draft" Answer)
        snapshot = self.graph.get_state(config)
        if snapshot.values and snapshot.values['messages']:
            last_msg = snapshot.values['messages'][-1]
            return last_msg.content # This is the draft answer
        return "Error: Could not generate draft."

    def approve(self, thread_id: str, approved_text: str):
        """Resume the graph with the Human's edited/approved answer."""
        config = {"configurable": {"thread_id": thread_id}}
        
        # 1. Get current state
        snapshot = self.graph.get_state(config)
        last_msg = snapshot.values['messages'][-1]
        
        # 2. OVERWRITE the agent's draft with the User's approved text
        # We keep the same ID so it looks like a correction
        self.graph.update_state(
            config, 
            {"messages": [AIMessage(content=approved_text, id=last_msg.id)]}
        )
        
        # 3. Resume execution (It will enter human_review -> END)
        for event in self.graph.stream(None, config):
            pass
            
        return "Verified and Finalized."

    # -----------------------------------------------------
    # File Operations (Mostly Unchanged)
    # -----------------------------------------------------

    def add_document(self, file_path: str) -> int: 
        """Load, split, embed and store document"""
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith(".txt"):
            loader = TextLoader(file_path)
        else:
            raise ValueError("Unsupported file type.")

        chunks = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300).split_documents(loader.load())

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        os.makedirs(self.vector_store_path, exist_ok=True)
        self.vectorstore.save_local(self.vector_store_path)
        return len(chunks)

    def clear_database(self):
        if os.path.exists(self.vector_store_path):
            shutil.rmtree(self.vector_store_path)
        self.vectorstore = None