from functools import lru_cache # used while making the function cacheable
from pinecone import Pinecone, ServerlessSpec
from app.config import settings
from langchain_groq import ChatGroq

# Local multilingual embedding integration
from langchain_huggingface import HuggingFaceEmbeddings

def clients():
    if not settings.groq_api_key or not settings.pinecone_api_key:
        raise ValueError("API keys for Groq and Pinecone must be set in the environment variables.")    
    return ChatGroq(api_key=settings.groq_api_key, model=settings.groq_chat_model), Pinecone(api_key=settings.pinecone_api_key)

@lru_cache(maxsize=1)
def embedding_client():
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True}
    )
    
def embed_documents(texts):
    return embedding_client().embed_documents(
        [f"passage: {text}" for text in texts]
    )
    
# Separate query embedding with E5 query prefix
def embed_query(query):
    return embedding_client().embed_query(
        f"query: {query}"
    )
    
def ensure_index():
    _, pc = clients()
    
    # E5 Small produces 384-dimensional vectors
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(
            name=settings.pinecone_index,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    return pc.Index(settings.pinecone_index)


#  Generate query vector locally

def search_kb(query, top_k=5):
    index = ensure_index()

    vector = embed_query(query)

    result = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True
    )

    return [
        {
            "page": m.metadata.get("page"),
            "text": m.metadata.get("text", ""),
            "score": round(m.score, 3),
            "source": "Gale Encyclopedia (2002)"
        }
        for m in result.matches
        if m.score >= 0.30
    ]
