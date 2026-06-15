from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from google import genai
from google.genai import types
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import chromadb
import tempfile
from langchain_chroma import Chroma

def main():
 load_dotenv()
 demo_basic_rag()
KNOWLEDGE_BASE = """
The user is a Computer Science Engineering student with experience in MERN stack development.
Education:
- Degree: Computer Science Engineering
Technical Skills:
- Java
- JavaScript
- Python
- C
- MongoDB
- Next.js 14
- Node.js
- Express.js
- Tailwind CSS

Projects:
1. AI Agent Operations Platform
   - Tracks AI agent activities
   - Monitors costs and failures
   - Stores audit logs
   - Supports human approval workflows

2. OCR Document Processing System
   - Uses Tesseract OCR
   - Extracts text from images
   - Processes scanned documents

3. Bitcoin and NIFTY 50 Research
   - Uses regression analysis
   - Uses Granger causality testing
   - Uses cross-correlation analysis
   - Data source: Yahoo Finance

4. Full Stack Web Applications
   - Authentication systems
   - MongoDB databases
   - REST APIs
   - Next.js frontend

Career Interests:
- Artificial Intelligence
- AI Agents
- AGI Research
- Full Stack Development
- Freelancing
- Open Source Contributions
- Cybersecurity

Content Creation:
- Interested in becoming a successful YouTuber
- Previously created meme content
- One reel achieved approximately 10 million views

Development Environment:
- Uses Windows
- Uses Kali Linux in VirtualBox
- Has experience with Java DSA

Current Learning Areas:
- Retrieval Augmented Generation (RAG)
- LangChain
- Vector Databases
- AI Agent Architectures
- System Design
"""
def create_kb():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    doc = Document(
        page_content=KNOWLEDGE_BASE,
        metadata={"source": "sample.txt"}
    )

    chunks = splitter.split_documents([doc])

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=tempfile.gettempdir()
    )

    return vectorstore
def demo_bm25_rag():
   splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
   )

   doc = Document(
        page_content=KNOWLEDGE_BASE,
        metadata={"source": "sample.txt"}
    )

   chunks = splitter.split_documents([doc])

   bm25_retriever = BM25Retriever.from_documents(documents=chunks, k=3)
   return bm25_retriever
def demo_basic_rag():
    vectorstore = create_kb()
    bm25_retriever = demo_bm25_rag()
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    ensemble_retriever = EnsembleRetriever(retrievers=[retriever, bm25_retriever], weights=[0.5, 0.5])
    llm = GoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.9)
    question = "what is the field i am studying and what are my career interests?"
    relevant_docs = ensemble_retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in relevant_docs])
    response = llm.invoke(f"Answer the question based on the following context: {context}\nQuestion: {question}")
    print(response)

if __name__ == "__main__":   
    main()