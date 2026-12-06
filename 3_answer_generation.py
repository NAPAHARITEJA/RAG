from langchain_chroma import Chroma
#from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
#from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage,SystemMessage

load_dotenv()

persistent_directory = "db/chroma_db"

#Load embeddings and vector store

#embedding_model = OpenAIEmbeddings(model_name="text-embedding-3-small")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory = persistent_directory,
    embedding_function = embedding_model,
    collection_metadata = {"hnsw:space":"cosine"}
)

#search for relevant documents

#query = "How much did Microsoft pay to acquire GitHub?"
query = "What was NVIDIA's first graphics accelerator called?"

retriever = db.as_retriever(search_kwargs={"k":5})

"""

retriever=db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k":5,
        "score_threshold":0.3       #only return chunks with cosine similarity >= 0.3
    }
    )

"""

relevant_docs=retriever.invoke(query)

print(f"User Query :{query}")
#Display results
print("-------------Context--------------")
for i,doc in enumerate(relevant_docs,1):
    print(f"Document {i}:\n{doc.page_content}\n")

#combine the query and the relevant document contents

combined_input = f"""Based on the following documents, please answer this question :{query}

Documents:
{chr(10).join([f"-{doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents,say "I don't have enough information to answer that question based on the provided documents." 
"""

#Create a ChatOpenAI model

#model= ChatOpenAI(model="gpt-4o")
#model=ChatGroq(model="llama-3.3-70b-versatile")
#model = ChatGroq(model="llama-3.1-8b-instant")
#model = ChatGroq(model="mixtral-8x7b-32768")
#model="gemma2-9b-it"
#model="deepseek-r1-distill-llama-70b"
#model="llama-3.2-3b-preview"
#model = ChatGroq(model="llama3-8b-8192")
#model = ChatGroq(model="gemma2-9b-it")

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

"""
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

model = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0
)
"""


#Define the messages for the model

messages=[
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content=combined_input),
]

#invoke the model with the combined input
result= model.invoke(messages)

#Display the full result and content only

print("\n----- Generated Response ------")
#print("Full result :")
#print(result)
print("Content only:")
print(result.content)