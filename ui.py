import gradio as gr
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm_model ='gemma3:1b'
llm = OllamaLLM(model=llm_model)

docs = []

with open('Files/sample kb.txt', 'r') as file:
    for line in file:
        docs.append(Document(page_content=line))

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectordb = Chroma.from_documents(docs, embeddings)

retriever = vectordb.as_retriever(search_kwargs={'k':3})

template = """
You are a helpful application support agent. 
Answer the question based only on the context below.
If you don't know the answer. Say I don't know and the ticket needs to be assigned to L2 team. 

Context: 
{context}

Question:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join( doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

def chat(question):
    return rag_chain.invoke(question)

ui = gr.Interface(
    fn=chat,
    inputs=gr.Textbox(label="Check knowledge base"),
    outputs=gr.Textbox(label="Answer"),
    title="KB Chatbot"
)

ui.launch()
