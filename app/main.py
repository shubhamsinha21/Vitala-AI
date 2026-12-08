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
from groq import Groq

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

# for checking health of application, whether running or not
@app.get('/app/health') 
def health():
    return {'status':'ok','configured':bool(settings.openai_api_key and settings.pinecone_api_key),'tavily':bool(settings.tavily_api_key)}

# chat route
@app.post('/api/chat')
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(default=None, alias='X-Conversation-ID')
):
    auth(authorization)
    
    if not settings.groq_api_key or not settings.pinecone_api_key:
        raise HTTPException(503,'Set OPENAI_API_KEY and PINECONE_API_KEY in .env')
    
    history=[x for x in payload.history if x.get('role') in ('user','assistant') and isinstance(x.get('content'),str)][:10]
    
    # sqlite persistent memory: reuse the same conversation thread
    thread_id = conversation_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        observation=inspect_image(payload.image_data)

        state=graph.invoke(
            {
                'question':payload.message,
                'history':history,
                'image_description':observation,
                'kb':[],
                'web':[],
                'answer':'',
                'route':''
            },
            config=config
        )
        
        return {
            'answer':state['answer'],
            'sources': [{'type':'pdf','page':x['page'],'score':x['score']} for x in state['kb']]+[{'type':'web','url':x['url'],'title':x['title']} for x in state['web']],
            'tools': ['pinecone']+(['tavily'] if state['route']=='web' and settings.tavily_api_key else [])+(['vision'] if observation else []),
            'conversation_id':thread_id
        }
    except HTTPException:
        raise
    except Exception as exc:
        print('Chat error:',repr(exc),flush=True)
        raise HTTPException(502,'AI service failed. Check server logs, credentials, Pinecone index, and connectivity.')


# transcribe route
@app.post('/api/transcribe')

async def transcribe(file:UploadFile=File(...),authorization:str|None=Header(default=None)):
    auth(authorization)
    
    data=await file.read(10_000_001)
    
    if len(data)>10_000_000:
    
        raise HTTPException(413,'Audio exceeds 10 MB')
    
    audio=io.BytesIO(data); audio.name='voice.webm'
    
    try:
        client = Groq(
            api_key=settings.groq_api_key,
            timeout=45
        )
        
        result = client.audio.transcriptions.create(
            model='whisper-large-v3',
            file=audio
        )
        
        return {'text': result.text}

    except Exception:
        raise HTTPException(502,'Speech transcription unavailable')


# speak route
@app.post('/api/speak')

def speak(
    payload: dict,
    authorization: str | None = Header(default=None)
):
    auth(authorization)

    text = str(payload.get('text', ''))[:3000]

    if not text.strip():
        raise HTTPException(400, 'Missing text')

    try:
        # Replaced OpenAI with Groq
        from groq import Groq
        import wave

        client = Groq(
            api_key=settings.groq_api_key,
            timeout=45
        )

        # Orpheus supports a maximum of 200 characters per request.
        # Split longer text into manageable chunks.
        chunks = []
        remaining = text.strip()

        while remaining:
            if len(remaining) <= 200:
                chunks.append(remaining)
                break

            split_at = remaining.rfind(' ', 0, 201)

            if split_at <= 0:
                split_at = 200

            chunks.append(remaining[:split_at].strip())
            remaining = remaining[split_at:].strip()

        # Generate speech using Groq Orpheus TTS
        audio_chunks = []

        for chunk in chunks:
            speech = client.audio.speech.create(
                model='canopylabs/orpheus-v1-english',
                voice='troy',
                input=chunk,
                response_format='wav'
            )

            audio_chunks.append(speech.content)

        # Combine individual WAV chunks into one WAV file
        output = io.BytesIO()
        audio_params = None

        with wave.open(output, 'wb') as combined:
            for audio_data in audio_chunks:
                with wave.open(io.BytesIO(audio_data), 'rb') as part:

                    params = part.getparams()

                    current_params = (
                        params.nchannels,
                        params.sampwidth,
                        params.framerate,
                        params.comptype,
                        params.compname
                    )

                    if audio_params is None:
                        audio_params = current_params

                        combined.setnchannels(params.nchannels)
                        combined.setsampwidth(params.sampwidth)
                        combined.setframerate(params.framerate)
                        combined.setcomptype(
                            params.comptype,
                            params.compname
                        )

                    elif audio_params != current_params:
                        raise ValueError('Incompatible audio formats')

                    combined.writeframes(part.readframes(part.getnframes()))

        # Returning WAV instead of MP3
        return Response(
            content=output.getvalue(),
            media_type='audio/wav'
        )

    except Exception:
        raise HTTPException(502, 'Speech synthesis unavailable')
