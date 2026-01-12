# Main task :
# upload doc --- send to fast API /upload
# ask ques -- send to fast api /query
# disp ans + sources 
# maintain hist of chat

import streamlit as st
import requests # comm happens via http(rest) methods not directly fastapi 
import json
import os

#  backend URL
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Configure Streamlit page
st.set_page_config(
    page_title="Simple RAG System",
    page_icon="None",
    layout="wide"
)

st.title(" Simple RAG System")
st.markdown("Upload documents and ask questions about them.")

# Sidebar for document upload
with st.sidebar:
    st.header(" Upload Documents")
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "txt"],
        accept_multiple_files=True, #allow multi upload
        help="Upload PDF or TXT files"
    )

    if uploaded_file:
        if st.button("Process Documents"): # prevent repeated upload
            with st.spinner("Processing documents..."):
                results = []
                progress_bar = st.progress(0)

                for idx, file in enumerate(uploaded_file):
                    try:
                        # Send each file to FastAPI backend
                        files = {"file": (file.name, file, file.type)}
                        response = requests.post(f"{API_URL}/upload", files=files) #http req
                        
                        if response.status_code == 200: # upload, chunk, embed, faiss store done 
                            result = response.json()
                            results.append(f"✅ {file.name}: {result['chunks_created']} chunks")
                        else:
                            results.append(f"❌ {file.name}: {response.text}")
                    
                    except requests.exceptions.ConnectionError:
                        results.append(f"❌ {file.name}: Cannot connect to backend")
                    except Exception as e:
                        results.append(f"❌ {file.name}: {str(e)}")

                    # Update progress
                    progress_bar.progress((idx + 1) / len(uploaded_file))

                # Display all results 
                for result in results:
                    if "✅" in result:
                        st.success(result)
                    else:
                        st.error(result)

    st.divider()
    
    # Clear database button
    if st.button(" Clear All Documents"):
        try:
            response = requests.delete(f"{API_URL}/clear")
            if response.status_code == 200:
                st.success("Database cleared!")
                st.rerun() #fresh session
        except Exception as e:
            st.error(f"Error: {str(e)}")

# Main area for chatting
st.header(" Ask Questions")

# Initialize chat history in session state as streamlit rerun script on every click and i/p
if "messages" not in st.session_state:
    st.session_state.messages = [] #list of dict

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]): # ui chat bubble 
        st.markdown(message["content"]) # markdown bcoz llm response might contain bullet, bold and code 
        
        # Show sources if available
        if "local_sources" in message and message["local_sources"]:
            with st.expander(" View Local Document Sources"): #expandable panel
                for i, source in enumerate(message["local_sources"]):
                    st.markdown(f"**Source {i+1}:**")
                    st.text(source["content"])
                    st.json(source["metadata"])

        if "web_sources" in message and message["web_sources"]:
            with st.expander(" View Web Sources"):
                for i, source in enumerate(message["web_sources"]):
                    st.markdown(f"**Source {i+1}:**")
                    st.text(source["content"])
                    st.json(source["metadata"])            

# Render i/p box, wait for enter and return none or str
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat permanently
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response from FastAPI
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Send query to backend 
                #HTTP POST, JSON body sent, /query called, rag pipeline executed, response returned
                response = requests.post(
                    f"{API_URL}/query",
                    json={"question": prompt}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result["answer"]
                    local_sources = result["local_sources"]
                    web_sources = result["web_sources"]
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Display sources --> current one as not in session state
                    if local_sources:
                        with st.expander(" View Local Document Sources"):
                            for i, source in enumerate(local_sources):
                                st.markdown(f"**Source {i+1}:**")
                                st.text(source["content"])
                                st.json(source["metadata"])

                    if web_sources:
                        with st.expander(" View Web Sources"):
                            for i, source in enumerate(web_sources):
                                st.markdown(f"**Source {i+1}:**")
                                st.text(source["content"])
                                st.json(source["metadata"])            
                    
                    # Add assistant message to chat
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "local_sources": local_sources,
                        "web_sources": web_sources
                    })
                else:
                    error_msg = f"Error: {response.text}" #backend error
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
            
            except requests.exceptions.ConnectionError: # network issues
                error_msg = " Cannot connect to backend. Make sure FastAPI is running!"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

# Footer with info
st.divider() # viusual horizontal separator ----
st.caption("Built with LangChain, FastAPI, and Streamlit")