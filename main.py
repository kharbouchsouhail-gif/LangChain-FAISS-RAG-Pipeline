#========================loading data : file / urls 

from langchain_community.document_loaders import TextLoader
from sentence_transformers.sentence_transformer.model import SentenceTransformer
loader = TextLoader("C:/Users/uaser/Desktop/AI/LANGCHAIN/PROJECT1/file.txt")
data=loader.load()
print(data)
print(data[0].page_content) # a summary of dat
print(data[0].metadata) # the name of data



# from langchain_community.document_loaders import UnstructuredURLLoader

# LoaderURL=UnstructuredURLLoader(
#     urls=[
#         "https://en.wikipedia.org/wiki/Machine_learning",
      
#     ]
# )

# data2=LoaderURL.load()
# print(data2[0]) # the first articale


#======================spliting data : by meaning 
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = "LangChain permet de manipuler du texte et de construire des applications LLM."

splitter = RecursiveCharacterTextSplitter(
    chunk_size=20,
    chunk_overlap=5
)

partiesOfText = splitter.split_text(text)



#=================EMBADING DATA : make it a vector (FAISS,openai embedding,huggingface embading ........)

from sentence_transformers import SentenceTransformer

enbedding_model = SentenceTransformer('all-MiniLM-L6-v2')
vectors = enbedding_model.encode(partiesOfText)
print(vectors)

#=================storing enbadding data : vector store (FAISS, chromaDB, pineconeDB, weaviateDB, qdrantDB ....)

import faiss
dimension = vectors.shape[1]
index = faiss.IndexFlatL2(dimension) #initialaize the index (table) dimension
index.add(vectors)#store the vectors in the index

#=================EXEMPLE retrieving (search) data : retriever (FAISS, chromaDB, pineconeDB, weaviateDB, qdrantDB ....)

query = "What is LangChain?"
query_vector = enbedding_model.encode([query])
k = 2 # number of nearest neighbors to retrieve
distances, indices = index.search(query_vector, k)# search the index for the query vector and retrieve the nearest neighbors
print("Indices of nearest neighbors:", indices)
print("Distances to nearest neighbors:", distances)

#=================using retriever in langchain

db = faiss.FAISS.from_documents(partiesOfText, vectors)
retriever = db.as_retriever()

#=================using retrieved data : LLM (GPT-3, BERT, T5, etc.)
from langchain_groq import ChatGroq

llm=ChatGroq(model="llama3-8b-8192")

#================= RAG : using retriever and LLM together : RetrievalQA (or RetrievalChain)
from langchain.chains import RetrievalQA
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

query = "What is this document about?"

result = qa.invoke(query)

print(result["result"])
