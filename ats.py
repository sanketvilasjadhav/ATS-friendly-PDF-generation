# ===============================
# REAL AI AGENT WITH DYNAMIC UI
# LangChain + Gemini + FAISS + Gradio
# Single File Implementation
# ===============================

# -------- INSTALL (Run once in Colab) --------
# !pip install -q langchain langchain-community langchain-google-genai
# !pip install -q faiss-cpu gradio pypdf

# -------- IMPORTS --------
import os
import gradio as gr

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool, AgentType

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS

# -------- API KEY --------
os.environ["GOOGLE_API_KEY"] = "PASTE_YOUR_GEMINI_API_KEY"

# -------- GLOBAL VECTOR DB --------
vectordb = None

# -------- LLM --------
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.4
)

# -------- MEMORY --------
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# -------- BASIC AI TOOL --------
def ai_chat(query):
    return llm.invoke(query).content

tools = [
    Tool(
        name="AI Assistant",
        func=ai_chat,
        description="General purpose AI assistant"
    )
]

# -------- AGENT --------
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=False
)

# -------- LOAD PDF → VECTOR DB --------
def load_pdf_knowledge(pdf_path):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.split_documents(pages)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )

    return FAISS.from_documents(docs, embeddings)

# -------- RAG FUNCTION --------
def rag_response(query):
    global vectordb

    if vectordb:
        docs = vectordb.similarity_search(query, k=3)
        context = "\n".join([d.page_content for d in docs])
        prompt = f"""
Use the following context to answer the question clearly.

Context:
{context}

Question:
{query}
"""
        return llm.invoke(prompt).content
    else:
        return agent.run(query)

# -------- UI FUNCTIONS --------
def chat(user_input, history):
    response = rag_response(user_input)
    history.append((user_input, response))
    return history, ""

def upload_pdf(file):
    global vectordb
    vectordb = load_pdf_knowledge(file.name)
    return "✅ PDF Knowledge Base Loaded Successfully!"

# -------- DYNAMIC UI --------
with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("## 🤖 Real AI Agent with Dynamic UI")
    gr.Markdown("Chat | Memory | Tools | RAG | PDF Upload")

    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(placeholder="Ask your question...")
    clear = gr.Button("Clear Chat")

    with gr.Row():
        pdf = gr.File(label="Upload PDF", file_types=[".pdf"])
        status = gr.Textbox(label="System Status")

    msg.submit(chat, [msg, chatbot], [chatbot, msg])
    clear.click(lambda: [], None, chatbot)
    pdf.upload(upload_pdf, pdf, status)

# -------- RUN --------
app.launch(share=True)
