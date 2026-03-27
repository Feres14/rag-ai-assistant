# RAG AI Assistant

This project implements a Retrieval-Augmented Generation (RAG) system using Large Language Models.

## Features
- Document-based question answering
- Semantic search with embeddings
- Integration with HuggingFace models
- FAISS vector database

## Tech Stack
- Python
- LangChain
- HuggingFace Transformers
- FAISS

## How it works
1. Documents are loaded and split into chunks
2. Embeddings are generated
3. Relevant context is retrieved
4. LLM generates an answer based on the context

## Run the project
pip install -r requirements.txt  
python app.py

## Example
Ask questions about your documents and get AI-generated answers.