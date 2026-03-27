from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

# Charger document
loader = TextLoader("data.txt")
documents = loader.load()

# Split
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# Vector DB
db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever()

# LLM (pipeline HuggingFace direct)
generator = pipeline("text-generation", model="gpt2")

# Question
query = input("Pose ta question : ")

# Récupération des documents pertinents
relevant_docs = retriever.invoke(query)

# Contexte
context = " ".join([doc.page_content for doc in relevant_docs])

# Prompt
prompt = f"Context: {context}\n\nQuestion: {query}\nAnswer:"

# Génération
result = generator(prompt, max_length=200, num_return_sequences=1)

print(result[0]["generated_text"])