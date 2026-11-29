import streamlit as st
import requests

# 1. Page Configuration
st.set_page_config(page_title="TaxMate Enterprise", page_icon="⚖️", layout="centered")
st.title("⚖️ TaxMate Pakistan")
st.caption("Enterprise RAG Assistant for Pakistani Tax Law")

# 2. Define the Backend Endpoint
# This must match the exact URL and port where your FastAPI server is running
API_URL = "http://127.0.0.1:8000/api/ask"

# 3. Initialize Frontend Memory (Session State)
# This keeps the chat history visible on the screen when the page refreshes
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # If the AI provided sources, display them in a neat dropdown
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Cited Legal Sources"):
                for source in msg["sources"]:
                    st.write(f"- {source}")

# 5. The Chat Input Box
# The := operator assigns the user's text to the 'prompt' variable AND checks if it's not empty
if prompt := st.chat_input("Ask a tax question (e.g., What is the tax rate for 3 million salary?)"):
    
    # Immediately display the user's question in the UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 6. Call the FastAPI Backend
    with st.chat_message("assistant"):
        with st.spinner("Analyzing tax documents..."):
            try:
                # --- NEW: Extract history to send to backend ---
                # We exclude the very last message because it's the current prompt
                history_to_send = [
                    {"role": m["role"], "content": m["content"]} 
                    for m in st.session_state.messages[:-1]
                ]
                # The exact JSON structure our FastAPI Pydantic schema expects
                payload = {"question": prompt, "chat_history": history_to_send}
                
                # Send the POST request across the network to FastAPI
                response = requests.post(API_URL, json=payload)
                
                # If the backend responds successfully (HTTP 200 OK)
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer")
                    sources = data.get("sources", [])
                    
                    # Display the AI's answer
                    st.markdown(answer)
                    
                    # Display the sources in an expander
                    if sources:
                        with st.expander("📚 Cited Legal Sources"):
                            for source in sources:
                                st.write(f"- {source}")
                                
                    # Save the AI's response to the frontend memory
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                    
                else:
                    st.error(f"Server Error {response.status_code}: The backend rejected the request.")
                    
            except requests.exceptions.ConnectionError:
                st.error("🚨 Cannot connect to the backend. Is your FastAPI server running on port 8000?")