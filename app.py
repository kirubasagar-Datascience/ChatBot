import os
from dotenv import load_dotenv
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
import streamlit as st

load_dotenv()

groq_api_key = os.getenv("groq_api_key")
model = ChatGroq(model = "gemma2-9b-it",groq_api_key = groq_api_key)
embedding = OllamaEmbeddings(model="nomic-embed-text:v1.5")
mydb = FAISS.load_local(folder_path="./faiss_index", embeddings = embedding,allow_dangerous_deserialization=True)
retriever = mydb.as_retriever(search_type = 'similarity',search_kwags={"k":6})

st.title("Kongu Engineering College")
query = st.chat_input("Ask anything")

system_prompt = (
    "you are an assistant for question answering task for a Netork"
    "Use the following piece of context to answer the question"
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system",system_prompt),
    ("human","{input}")
])

if query:
    question_answer_chain = create_stuff_documents_chain(model,prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    response = rag_chain.invoke({'input':query})
    st.write(response['answer'])