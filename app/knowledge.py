from functools import lru_cache # used while making the function cacheable
from pinecone import Pinecone, ServerlessSpec
from app.config import settings
from langchain_groq import ChatGroq

def clients():
    if not settings.groq_api_key or not settings.pinecone_api_key:
        raise ValueError("API keys for Groq and Pinecone must be set in the environment variables.")    
    return ChatGroq(api_key=settings.groq_api_key, model=settings.groq_chat_model), Pinecone(api_key=settings.pinecone_api_key)

def ensure_index():
    _, pc = clients()
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(name=settings.pinecone_index, dimensio=1536, metric="cosine", spec=ServerlessSpec(cloud='aws', region='us-east-1'))
    return pc.Index(settings.pinecone_index)

def embed(texts):
    ai, _ = clients()
    return [x.embedding for x in ai.embeddings.create(model=settings.groq_embed_model, input=texts).data]
