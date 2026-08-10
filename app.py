import streamlit as st
import tempfile
import os
import faiss
import numpy as np
import json
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="EXAMPRO AI", page_icon="🎓", layout="wide")

# --- CUSTOM CSS FOR ULTRA-MODERN LOOK ---
st.markdown("""
<style>
    /* Main Background & Typography */
    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #0F172A;
        font-weight: 700;
    }
    
    /* MCQ Card Styling */
    .mcq-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .mcq-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    .mcq-question {
        font-size: 1.15rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 16px;
    }
    .mcq-option {
        background-color: #F1F5F9;
        padding: 12px 16px;
        margin-bottom: 8px;
        border-radius: 8px;
        color: #334155;
        border: 1px solid transparent;
    }
    .mcq-option:hover {
        background-color: #E2E8F0;
        border-color: #CBD5E1;
    }
    
    /* Interactive Answer Reveal */
    details {
        margin-top: 16px;
        background-color: #EFF6FF;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #3B82F6;
    }
    summary {
        font-weight: 600;
        color: #2563EB;
        cursor: pointer;
        outline: none;
    }
    .answer-text {
        margin-top: 12px;
        color: #1D4ED8;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎓 EXAMPRO AI")
st.markdown("Your intelligent study companion. Upload a document, chat with it, or generate smart quizzes.")

# --- INITIALIZE SESSION STATE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "embedding_model" not in st.session_state:
    with st.spinner("Loading AI models..."):
        st.session_state.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- SIDEBAR: SETTINGS & UPLOAD ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Google Gemini API Key", type="password", help="Securely enter your API key")
    
    st.markdown("---")
    st.header("📂 Document Setup")
    uploaded_file = st.file_uploader("Upload Study Material", type=["pdf"])
    
    if st.button("Analyze Document", type="primary", use_container_width=True):
        if not api_key:
            st.error("API Key is required.")
        elif not uploaded_file:
            st.error("Please upload a PDF.")
        else:
            with st.spinner("Analyzing document structure..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_file_path = tmp_file.name

                try:
                    loader = PyPDFLoader(tmp_file_path)
                    documents = loader.load()
                    
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
                    docs = text_splitter.split_documents(documents)
                    chunks = [doc.page_content for doc in docs]
                    
                    embeddings = st.session_state.embedding_model.encode(chunks, convert_to_numpy=True).astype("float32")
                    
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatL2(dimension)
                    index.add(embeddings)
                    
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.success("✅ Document ready for EXAMPRO!")
                    
                except Exception as e:
                    st.error(f"Error processing file: {e}")
                finally:
                    os.unlink(tmp_file_path)

# --- HELPER FUNCTIONS ---
def retrieve_context(query, top_k=4):
    if not st.session_state.index or not st.session_state.chunks:
        return ""
    query_vec = st.session_state.embedding_model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = st.session_state.index.search(query_vec, top_k)
    results = [st.session_state.chunks[i] for i in indices[0]]
    return "\n\n".join(results)

def get_gemini_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview", 
        temperature=0.7,
        api_key=api_key
    )

def extract_json_from_response(text):
    """Attempts to extract JSON array from LLM response"""
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    return None

# --- MAIN INTERFACE ---
if st.session_state.index is not None:
    tab1, tab2, tab3 = st.tabs(["💬 Tutor Chat", "🎯 Smart MCQs", "🧠 Content Generator"])
    
    # --- TAB 1: CHAT INTERFACE ---
    with tab1:
        st.subheader("Chat with your Document")
        
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])
            
        user_query = st.chat_input("E.g., Can you explain the main concept of chapter 2?")
        if user_query:
            if not api_key:
                st.warning("API key missing.")
            else:
                st.chat_message("user").write(user_query)
                st.session_state.chat_history.append({"role": "user", "content": user_query})
                
                with st.spinner("Analyzing..."):
                    context = retrieve_context(user_query)
                    final_prompt = f"Answer clearly based ONLY on this context:\n\n{context}\n\nQuestion: {user_query}"
                    
                    model = get_gemini_model()
                    response = model.invoke(final_prompt)
                    
                    st.chat_message("assistant").write(response.text)
                    st.session_state.chat_history.append({"role": "assistant", "content": response.text})

    # --- TAB 2: MCQ GENERATOR (MODERN CARDS) ---
    with tab2:
        st.subheader("Generate Interactive MCQs")
        col1, col2 = st.columns([3, 1])
        with col1:
            mcq_topic = st.text_input("Topic Focus (optional):", placeholder="E.g., Machine Learning Basics")
        with col2:
            num_mcqs = st.number_input("Count", min_value=1, max_value=10, value=3)
        
        if st.button("Generate Cards ⚡", type="primary"):
            if not api_key:
                st.warning("API key missing.")
            else:
                with st.spinner("Crafting precise questions..."):
                    search_query = mcq_topic if mcq_topic else "Core concepts and main ideas"
                    context = retrieve_context(search_query, top_k=6)
                    
                    # Force JSON output for structured UI rendering
                    prompt = f"""
                    Based on the context below, generate {num_mcqs} multiple choice questions.
                    You MUST respond strictly with a valid JSON array. Do not add markdown blocks or outside text.
                    Format exactly like this:
                    [
                      {{
                        "question": "What is...?",
                        "options": ["A) Option 1", "B) Option 2", "C) Option 3", "D) Option 4"],
                        "answer": "A) Option 1",
                        "explanation": "Short reason why."
                      }}
                    ]
                    
                    Context:
                    {context}
                    """
                    model = get_gemini_model()
                    response = model.invoke(prompt)
                    
                    mcq_data = extract_json_from_response(response.text)
                    
                    if mcq_data:
                        for i, mcq in enumerate(mcq_data):
                            # Render custom HTML cards
                            options_html = "".join([f'<div class="mcq-option">{opt}</div>' for opt in mcq['options']])
                            card_html = f"""
                            <div class="mcq-card">
                                <div class="mcq-question">Q{i+1}: {mcq['question']}</div>
                                <div>{options_html}</div>
                                <details>
                                    <summary>Reveal Answer</summary>
                                    <div class="answer-text">✓ {mcq['answer']}</div>
                                    <div style="margin-top: 8px; font-size: 0.9em; color: #475569;">
                                        {mcq.get('explanation', '')}
                                    </div>
                                </details>
                            </div>
                            """
                            st.markdown(card_html, unsafe_allow_html=True)
                    else:
                        st.error("Failed to generate structured MCQs. The AI returned an unexpected format. Please try again.")
                        with st.expander("Show raw AI response"):
                            st.write(response.text)

    # --- TAB 3: CUSTOM GENERATION ---
    with tab3:
        st.subheader("Study Material Generator")
        task_type = st.selectbox("Output Format:", ["Detailed Summary", "Fill in the Blanks", "Key Terms & Definitions"])
        specific_focus = st.text_area("Specific Instructions:", placeholder="E.g., Focus only on the formulas...")
        
        if st.button("Generate Material 📝"):
            if not api_key:
                st.warning("API key missing.")
            else:
                with st.spinner("Generating beautiful notes..."):
                    search_query = specific_focus if specific_focus else task_type
                    context = retrieve_context(search_query, top_k=5)
                    
                    prompt = f"""
                    Act as an expert tutor. Based strictly on the context below, generate a beautiful, highly-readable {task_type}.
                    Instructions: {specific_focus}
                    Use bullet points, bold text, and markdown formatting to make it look highly professional.
                    
                    Context:
                    {context}
                    """
                    model = get_gemini_model()
                    response = model.invoke(prompt)
                    
                    st.markdown(f"""
                    <div style="background-color: white; padding: 30px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);">
                        {response.text}
                    </div>
                    """, unsafe_allow_html=True)

else:
    # Empty State
    st.markdown("""
    <div style="text-align: center; margin-top: 50px; padding: 40px; background-color: white; border-radius: 16px; border: 1px dashed #CBD5E1;">
        <h2 style="color: #64748B;">No Document Loaded</h2>
        <p style="color: #94A3B8; font-size: 1.1rem;">Enter your API key and upload a PDF in the sidebar to begin your study session.</p>
    </div>
    """, unsafe_allow_html=True)