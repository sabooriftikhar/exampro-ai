import streamlit as st
import tempfile
import os
import faiss
import numpy as np
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="EXAMPRO AI", page_icon="📚", layout="wide")
st.title("EXAMPRO AI")

# --- INITIALIZE SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "embedding_model" not in st.session_state:
    # Load embedding model once to save time
    with st.spinner("Loading embedding model..."):
        st.session_state.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- SIDEBAR: SETTINGS & UPLOAD ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Google Gemini API Key", type="password", help="Get this from Google AI Studio")
    
    st.markdown("---")
    st.header("📂 Document Upload")
    uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])
    
    if st.button("Process Document", type="primary"):
        if not api_key:
            st.error("Please provide an API Key first.")
        elif not uploaded_file:
            st.error("Please upload a PDF file.")
        else:
            with st.spinner("Processing PDF... This might take a moment."):
                # 1. Save uploaded file to a temporary location
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_file_path = tmp_file.name

                try:
                    # 2. Extract and Split Text
                    loader = PyPDFLoader(tmp_file_path)
                    documents = loader.load()
                    
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
                    docs = text_splitter.split_documents(documents)
                    chunks = [doc.page_content for doc in docs]
                    
                    # 3. Create Embeddings
                    embeddings = st.session_state.embedding_model.encode(chunks, convert_to_numpy=True).astype("float32")
                    
                    # 4. Create FAISS Index
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatL2(dimension)
                    index.add(embeddings)
                    
                    # Save to session state
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.success("✅ Document processed successfully!")
                    
                except Exception as e:
                    st.error(f"Error processing file: {e}")
                finally:
                    # Cleanup temp file
                    os.unlink(tmp_file_path)

# --- HELPER FUNCTIONS ---
def retrieve_context(query, top_k=3):
    if not st.session_state.index or not st.session_state.chunks:
        return ""
    
    query_vec = st.session_state.embedding_model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = st.session_state.index.search(query_vec, top_k)
    results = [st.session_state.chunks[i] for i in indices[0]]
    return "\n\n".join(results)

def get_gemini_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview", # Updated to stable flash model (you can use your preview model if needed)
        temperature=0.7,
        api_key=api_key
    )

# --- MAIN INTERFACE ---
if st.session_state.index is not None:
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📝 Generate MCQs", "🧠 Generate Quiz/Summary"])
    
    # --- TAB 1: CHAT INTERFACE ---
    with tab1:
        st.subheader("Ask questions about your document")
        
        # Display chat history
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])
            
        # Chat input
        user_query = st.chat_input("Ask a question about the PDF...")
        if user_query:
            if not api_key:
                st.warning("Please enter your API key in the sidebar.")
            else:
                # Display user message
                st.chat_message("user").write(user_query)
                st.session_state.chat_history.append({"role": "user", "content": user_query})
                
                # Retrieve and generate response
                with st.spinner("Thinking..."):
                    context = retrieve_context(user_query)
                    final_prompt = f"Answer the question based only on the context below:\n\nContext:\n{context}\n\nQuestion:\n{user_query}"
                    
                    model = get_gemini_model()
                    response = model.invoke(final_prompt)
                    
                    # Display AI response
                    st.chat_message("assistant").write(response.text)
                    st.session_state.chat_history.append({"role": "assistant", "content": response.text})

    # --- TAB 2: MCQ GENERATOR ---
    with tab2:
        st.subheader("Generate Multiple Choice Questions")
        mcq_topic = st.text_input("Enter a specific topic from the PDF (or leave blank for general):")
        num_mcqs = st.slider("Number of MCQs", min_value=1, max_value=10, value=5)
        
        if st.button("Generate MCQs"):
            if not api_key:
                st.warning("Please enter your API key in the sidebar.")
            else:
                with st.spinner("Generating MCQs..."):
                    search_query = mcq_topic if mcq_topic else "Summary and key points"
                    context = retrieve_context(search_query, top_k=5)
                    
                    prompt = f"""
                    Based on the following context, generate {num_mcqs} multiple choice questions.
                    Format each question clearly with 4 options (A, B, C, D) and specify the correct answer at the end.
                    
                    Context:
                    {context}
                    """
                    model = get_gemini_model()
                    response = model.invoke(prompt)
                    st.markdown(response.text)

    # --- TAB 3: CUSTOM GENERATION (Summary/Quiz) ---
    with tab3:
        st.subheader("Custom Content Generation")
        task_type = st.selectbox("What would you like to generate?", ["Detailed Summary", "Short Quiz (Fill in the blanks)", "Flashcards"])
        specific_focus = st.text_area("Specific focus area or instructions (optional):")
        
        if st.button("Generate Content"):
            if not api_key:
                st.warning("Please enter your API key in the sidebar.")
            else:
                with st.spinner(f"Generating {task_type}..."):
                    search_query = specific_focus if specific_focus else task_type
                    context = retrieve_context(search_query, top_k=5)
                    
                    prompt = f"""
                    Based on the following context, please generate a: {task_type}.
                    Additional instructions: {specific_focus}
                    
                    Context:
                    {context}
                    """
                    model = get_gemini_model()
                    response = model.invoke(prompt)
                    st.markdown(response.text)

else:
    # Welcome screen before PDF is processed
    st.info("👈 Please enter your Google Gemini API Key and upload a PDF in the sidebar to get started.")
    st.markdown("""
    ### Features:
    - 💬 **Interactive Chat:** Ask specific questions and get answers based strictly on the document context.
    - 📝 **MCQ Generator:** Quickly generate multiple-choice questions for studying or assessments.
    - 🧠 **Smart Summaries & Quizzes:** Create flashcards, fill-in-the-blank quizzes, or detailed chapter summaries instantly.
    """)