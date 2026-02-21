import os
import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Step 1: Page Configuration
st.set_page_config(page_title="C++ RAG ChatBot", page_icon="💬")
st.title("💬 C++ RAG ChatBot")
st.write("Ask any questions related to C++ introduction")

# Step 2: Load Environment variables
load_dotenv()

# Step 3: Cache document loading
@st.cache_resource
def load_vector_store():
    # Step A: Load Document
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    # Step B: Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_documents = text_splitter.split_documents(documents)

    # Step C: Embedding
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Step D: Create FAISS vector store
    db = FAISS.from_documents(final_documents, embedding)
    return db

# Vector database runs only once because of cache
db = load_vector_store()

# User input
query = st.text_input("Enter your questions about C++:")
if query:
    # Search FAISS database
    documents = db.similarity_search(query, k=3)

    st.subheader("📒 Retrieved Context")
    for i, doc in enumerate(documents):
        st.markdown(f"**Result {i+1}:**")
        st.write(doc.page_content)

# import os
# import streamlit as st
# from dotenv import load_dotenv

# #langchan imports
# from langchain_community.document_loaders import TextLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingFace import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# #windows +v=emoji
# #Step 1: Page Confuguation
# st.set_page_config(page_title="C++ RAG ChatBot",page_icon="💬")
# st.title("💬 C++ RAG ChatBot")
# st.write("Ask any questions rrelated to C++ introduction")

# #Step 2:Load Environment variables
# load_dotenv()

# #Ste 3:Cache document loading
# @st.cache_resource
# def load_vetor_store():
#     #Step A:Load Documet
#     loader=TextLoader("C++_Introduction.txt", encoding="utf-8")
#     documents=loader.load()

#     #Step B: Split text
#     text_splitter=RecursiveCharacterTextSplitter(
#         chunk_size=200,
#         chunk_overlap=20
#         #chunk overlap- 20 charcters overlap
#         #overlap helps maintain context continuity
#     )
#     final_documents = text_splitter.split_documents(documents)

#     #Step C:Embedding
#     embedding=HuggingFaceEmbeddings(
#         model_name="all-miniLM-L6-v2"
#         #This is the embedding model
#     )

#     #Step D: Create FAISS vector store
#     #converts each chunk to embedding, then stores them and make searchable
#     db = FAISS.from_documents(final_documents,embedding)
#     #return FAISS database
#     return db
# #vector database runs only once because of cache concepts
# db=load_vetor_store()
# #user input
# query = st.text_input("Enter your questions about c++:")
# if(query):
#     #converts user questions to embeddings
#     #searches FAISS database
#     #returns top 3 similar chunks
#     document = db.similarity_search(query, k=3)

#     st.subheader("📒 Retrived Context")
#     for i, doc in enumerate(document):
#         st.markdown(f"**Result : {i+1} : **")
#         st.write(doc.page_content)
