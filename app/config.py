import os
import certifi
from dotenv import load_dotenv

load_dotenv()

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str = ''
    pinecone_api_key: str = ''
    tavilo_api_key: str = ''
    pinecone_index: str = 'agentic-medical-chatbot'
    groq_chat_model: str = 'openai/gpt-oss-20b'
    groq_vision_model: str = 'qwen/qwen3.8-27b'
    groq_embed_model: str = 'intfloat/multilingual-e5-small'
    api_token: str = ''
    allowed_origins: str = 'http://localhost:8000,http://127.0.0.1:8000'
    model_config = SettingsConfigDict(env_file=".env", extra='ignore')
    
    
settings = Settings()