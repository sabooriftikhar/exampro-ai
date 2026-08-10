# 🎓 EXAMPRO AI

> AI-powered PDF study assistant using Retrieval-Augmented Generation (RAG), Google Gemini, FAISS, and Sentence Transformers for context-grounded document chat, MCQ generation, summaries, and intelligent study material creation.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![RAG](https://img.shields.io/badge/RAG-Retrieval--Augmented%20Generation-purple)
![Gemini](https://img.shields.io/badge/Google%20Gemini-LLM-4285F4)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-green)
![LangChain](https://img.shields.io/badge/LangChain-Framework-orange)
![Sentence Transformers](https://img.shields.io/badge/Sentence%20Transformers-Embeddings-yellow)

---

## 📚 Overview

**EXAMPRO AI** is an AI-powered study assistant that allows students to upload PDF study material and interact with it using natural language.

Instead of asking a general-purpose LLM to answer questions from its own knowledge, EXAMPRO AI first retrieves the most relevant sections from the uploaded document and then provides that context to Google Gemini.

This creates a **Retrieval-Augmented Generation (RAG)** pipeline where responses are grounded in the user's study material.

The application also provides AI-powered educational tools for generating:

- 💬 Document-based Q&A
- 🎯 Multiple-choice questions
- 📝 Detailed summaries
- 🧠 Fill-in-the-blank questions
- 📖 Key terms and definitions

---

# ✨ Features

- 📄 Upload PDF study material
- 🔍 Semantic document search
- 🧠 Retrieval-Augmented Generation (RAG)
- 💬 Chat with uploaded documents
- 🤖 Google Gemini-powered responses
- 🔢 Sentence Transformer embeddings
- ⚡ FAISS vector similarity search
- 🎯 Context-aware MCQ generation
- 📝 AI-generated study summaries
- 🧠 Fill-in-the-blank generation
- 📖 Key terms and definitions
- 🎨 Modern Streamlit interface
- 💾 Session-based chat history
- 🔐 API key input through the UI
- 📚 Context-grounded answers

---

# 🧠 How RAG Works

The core architecture follows a standard Retrieval-Augmented Generation pipeline.

```text
                    PDF Document
                         │
                         ▼
                  PyPDFLoader
                         │
                         ▼
                  Text Extraction
                         │
                         ▼
              Recursive Text Splitter
                         │
                         ▼
                  Text Chunks
                         │
                         ▼
            Sentence Transformer Model
                         │
                         ▼
                  Embeddings
                         │
                         ▼
                   FAISS Index
                         │
                         │
                         ▼
                    User Query
                         │
                         ▼
            Query Embedding Generation
                         │
                         ▼
                  FAISS Search
                         │
                         ▼
             Relevant Document Chunks
                         │
                         ▼
                Context + User Query
                         │
                         ▼
                 Google Gemini
                         │
                         ▼
                  Grounded Response
