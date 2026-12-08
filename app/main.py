# importing all the necessary libraries
import base64
import io
import secrets
from pathlib import Path
from  fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import  HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from uuid import uuid4
from app.config import settings
from app.agent import graph
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# redirects fastapi to template and static files

ROOT=Path(__file__).resolve().parent.parent
app=FastAPI(title='Medical Agent Educational API',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=settings.allowed_origins.split(','),allow_credentials=False,allow_methods=['GET','POST'],allow_headers=['Authorization','Content-Type'])
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')

# performing request verification
class ChatRequest(BaseModel):
    message: str = Field(min_length=1,max_length=4000) # length of msg
    history: list[dict[str,str]] = Field(default_factory=list,max_length=10)
    image_data: str | None = None 
    
# authentication
def auth(authorization: str | None):
    if settings.api_token and not secrets.compare_digest(authorization or '',f'Bearer {settings.api_token}'):
        raise HTTPException(status_code=401,detail='Invalid API token')

def inspect_image(data):
    if not data:
        return ''
    try:
        header,payload=data.split(',',1)
        
        mime=header.split(';')[0].split(':')[1]
        
        raw=base64.b64decode(payload,validate=True)
        
        if mime not in ('image/jpeg','image/png','image/webp') or len(raw)>5_000_000:
            raise ValueError('Only JPEG/PNG/WebP under 5MB supported')
        
    except (ValueError,IndexError) as exc:
        
        raise HTTPException(status_code=400,detail=f'Invalid image: {exc}')
    
    client = ChatGroq(
        model=settings.groq_vision_model,
        api_key=settings.groq_api_key,
        timeout=45,
        max_retries=1
    )
    
    # groq vision model
    result = client.invoke([
        HumanMessage(
            content=[
                {
                    'type': 'text',
                    'text': 'Describe only objectively visible medical-relevant features. Do not diagnose, estimate severity, or assert absence of illness. If image unclear, say so.'
                },
                {
                    'type': 'image_url',
                    'image_url': {
                        'url': data
                    }
                }
            ]
        )
    ])
    
    return result.content or ''

# lets define routes

@app.get('/', response_class=HTMLResponse)
def home():
    return (ROOT/'templates'/'index.html').read_text(encoding='utf-8')

@app.get('/app/health')
def health():
    return {'status':'ok','configured':bool(settings.openai_api_key and settings.pinecone_api_key),'tavily':bool(settings.tavily_api_key)}