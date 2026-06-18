# C++ RAG ChatBot

A Retrieval-Augmented Generation (RAG) based chatbot built using Streamlit, LangChain, Hugging Face Embeddings, and FAISS Vector Database. The application allows users to ask questions related to C++ programming concepts and retrieves the most relevant information from a custom knowledge base.

## Features

* Interactive Streamlit web interface
* Document loading using LangChain
* Text chunking with RecursiveCharacterTextSplitter
* Semantic search using Hugging Face Embeddings
* Fast similarity search with FAISS Vector Store
* Cached vector database for improved performance
* Retrieval of top relevant context chunks based on user queries

## Technologies Used

* Python
* Streamlit
* LangChain
* Hugging Face Sentence Transformers
* FAISS
* Python Dotenv

## Project Workflow

1. Load C++ knowledge base from a text file.
2. Split the document into smaller chunks.
3. Generate embeddings using the `all-MiniLM-L6-v2` model.
4. Store embeddings in a FAISS vector database.
5. Accept user queries through the Streamlit interface.
6. Retrieve the most relevant document chunks using similarity search.
7. Display the retrieved context to the user.

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Future Enhancements

* Integrate Large Language Models (LLMs) for answer generation.
* Support PDF and multiple document formats.
* Add chat history functionality.
* Deploy on Streamlit Cloud.
* Support multiple programming languages.

```
```
