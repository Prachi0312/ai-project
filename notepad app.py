from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# Split into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Convert to embeddings
embeddings = OllamaEmbeddings(model="llama3")
db = FAISS.from_documents(docs, embeddings)

# Load model
llm = Ollama(model="llama3")

# Chat loop
while True:
    query = input("\nAsk something about PDF: ")

    if query.lower() == "exit":
        break

    # Search relevant chunks
    docs = db.similarity_search(query)

    # Combine context
    context = "\n".join([doc.page_content for doc in docs])

    # Ask model
    response = llm.invoke(f"Answer based on this:\n{context}\n\nQuestion: {query}")

    print("\nAnswer:\n", response)