from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from google import generativeai as genai
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


########################
# Connect Gemini Client
########################
def connect_gemini():
    load_dotenv()
    gemini_key = os.getenv("GEMINI_KEY")
    if not gemini_key:
        raise ValueError("❌ GEMINI_KEY not found in environment variables.")
    genai.configure(api_key=gemini_key)
    print("✅ Gemini client configured successfully.")
    return genai


########################
# Check Gemini is working
########################
def check_gemini(genai_client):
    try:
        model = genai_client.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content("Hello Gemini, are you working?")
        print("✅ Gemini test response:", response.text)
    except Exception as e:
        print("❌ Gemini test failed:", e)


########################
# Load PDF
########################
def load_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    pages = [page for page in loader.lazy_load()]
    print(f"✅ Loaded {len(pages)} pages from {file_path}")
    return pages


########################
# Display PDF Pages
########################
def display_pdf(pages):
    print("----- PDF PAGES -----")
    for i, page in enumerate(pages, start=1):
        print(f"Page {i}:\n{page.page_content[:500]}...")  # show first 500 chars
    print("---------------------\n")


########################
# Split into chunks
########################
def split_pdf_chunks(pages, chunk_size=500, chunk_overlap=10):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True
    )
    chunks = splitter.split_documents(pages)
    return chunks


########################
# Print chunks
########################
def print_chunks(chunks):
    print(f"✅ Total chunks created: {len(chunks)}\n")
    for i, chunk in enumerate(chunks, start=1):
        print(f"----- CHUNK {i}/{len(chunks)} -----")
        print(chunk.page_content.strip())
        print(f"----- END OF CHUNK {i} -----\n")

########################
# Embeding 
########################
def embed_chunks(chunks):
    embeddings_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GEMINI_KEY")   # 👈 explicitly pass key
    )
    # Generate embeddings for all chunks
    embeddings = embeddings_model.embed_documents([chunk.page_content for chunk in chunks])
    return embeddings


########################
# Display embeddings
########################
def display_embeddings(embeddings):
    print(f"✅ Total embeddings created: {len(embeddings)}\n")
    for i, embedding in enumerate(embeddings, start=1):
        print(f"----- EMBEDDING {i}/{len(embeddings)} -----")
        print(embedding)
        print(f"----- END OF EMBEDDING {i} -----\n")


########################
# Vector store using Chroma
########################
def create_vector_store(chunks):
    embeddings_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GEMINI_KEY")   # 👈 explicitly pass key
    )
    vector_store = Chroma.from_documents(chunks, embeddings_model)
    return vector_store


########################
# Ask Query and acturate scource and max score show content
########################
########################
# Ask Query and show source + score + content
########################
def ask_query(vector_store, query, k=3):
    # Use similarity_search_with_score to also get the distance/score
    results = vector_store.similarity_search_with_score(query, k=k)
    print(f"🔍 Top {k} results for query: '{query}'\n")
    
    for i, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "Unknown")
        page   = doc.metadata.get("page", "N/A")
        
        print(f"----- RESULT {i} -----")
        print(f"📄 Source: {source}, Page: {page}")
        print(f"⭐ Score: {score:.4f}")
        print("📑 Content:\n", doc.page_content.strip())
        print(f"----- END OF RESULT {i} -----\n")


########################
# Main entry point
########################
def main():
    genai_client = connect_gemini()
    check_gemini(genai_client)
    pages = load_pdf("./resume.pdf")
    chunks = split_pdf_chunks(pages, chunk_size=500, chunk_overlap=10)

    # Print chunks
    # print_chunks(chunks)

    vector_store = create_vector_store(chunks)

    query = "Who is junaid Ameer Khan"
    ask_query(vector_store, query)

if __name__ == "__main__":
    main()
