# importing all the necessary libraries
import base64
import io
import secrets
from pathlib import Path
from  fastapi import FastAPI, File, Header, HTTPException, UploadFile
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

# audio chunking
import wave

# adding import for image resizing
from PIL import Image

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
    
class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    
# authentication
def auth(authorization: str | None):
    if settings.api_token and not secrets.compare_digest(authorization or '',f'Bearer {settings.api_token}'):
        raise HTTPException(status_code=401,detail='Invalid API token')


# helper function for resizing image to make it suitable for groq vision model

def resize_image(image_bytes: bytes, max_pixels: int = 30_000_000) -> bytes:
    """
    Resize an image if it exceeds the maximum pixel count.
    Preserves aspect ratio and converts the result to JPEG.
    """

    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert("RGB")

    width, height = image.size
    total_pixels = width * height

    if total_pixels > max_pixels:
        scale = (max_pixels / total_pixels) ** 0.5

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

    output = io.BytesIO()

    image.save(
        output,
        format="JPEG",
        quality=90,
        optimize=True
    )

    return output.getvalue()


def inspect_image(data):
    if not data:
        return ''

    if len(data) > 6_700_000:
        raise HTTPException(400, 'Image exceeds 5 MB')

    try:
        header, payload = data.split(',', 1)

        mime = header.split(';')[0].split(':')[1]

        raw = base64.b64decode(payload, validate=True)

        if mime not in ('image/jpeg', 'image/png', 'image/webp') or len(raw) > 5_000_000:
            raise ValueError('Only JPEG/PNG/WebP under 5MB supported')

        # Resize image if it exceeds Groq's pixel limit
        raw = resize_image(raw)

        # Encode the resized image
        encoded = base64.b64encode(raw).decode('utf-8')

        # Resized image is now JPEG
        image_url = f'data:image/jpeg;base64,{encoded}'

    except (ValueError, IndexError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f'Invalid image: {exc}'
        )

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f'Unable to process image: {exc}'
        )

    client = ChatGroq(
        model=settings.groq_vision_model,
        api_key=settings.groq_api_key,
        timeout=45,
        max_retries=1
    )

    # Groq vision model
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
                        'url': image_url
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
    return {'status':'ok','configured':bool(settings.groq_api_key and settings.pinecone_api_key),'tavily':bool(settings.tavily_api_key)}

# chat route
@app.post('/api/chat')
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(default=None, alias='X-Conversation-ID')
):
    auth(authorization)
    
    if not settings.groq_api_key or not settings.pinecone_api_key:
        raise HTTPException(503,'Set GROQ_API_KEY and PINECONE_API_KEY in .env')
    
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

# splitting text in chunks to get read aloud 

def split_text(text: str, max_chars: int = 200) -> list[str]:
    """
    Split text into chunks of at most 200 characters.
    Prefer sentence boundaries and avoid splitting words.
    """

    chunks = []

    text = text.strip()

    while text:
        if len(text) <= max_chars:
            chunks.append(text)
            break

        # Look for sentence punctuation within the character limit
        split_at = max(
            text.rfind(".", 0, max_chars + 1),
            text.rfind("!", 0, max_chars + 1),
            text.rfind("?", 0, max_chars + 1)
        )

        # Prefer sentence boundaries when reasonably close
        if split_at < 100:
            split_at = text.rfind(" ", 0, max_chars + 1)

        # Fallback if no suitable space is found
        if split_at <= 0:
            split_at = max_chars

        chunks.append(text[:split_at + (1 if text[split_at:split_at + 1] in ".!?" else 0)].strip())

        text = text[len(chunks[-1]):].strip()

    return chunks

# speak route


# speak route

@app.post('/api/speak')
def speak(
    payload: SpeakRequest,
    authorization: str | None = Header(default=None)
):
    auth(authorization)

    text = payload.text.strip()

    if not text:
        raise HTTPException(400, 'Missing text')

    if not settings.groq_api_key:
        raise HTTPException(503, 'Groq API key not configured')

    try:
        # Split the complete answer into chunks of maximum 200 characters
        chunks = split_text(text)

        client = Groq(
            api_key=settings.groq_api_key,
            timeout=45
        )

        audio_frames = []
        audio_params = None

        # Generate speech for each chunk
        for chunk in chunks:

            speech = client.audio.speech.create(
                model='canopylabs/orpheus-v1-english',
                voice='troy',
                input=chunk,
                response_format='wav'
            )

            # Read the generated WAV audio bytes
            audio_bytes = speech.read()

            with wave.open(io.BytesIO(audio_bytes), 'rb') as wav:

                current_params = wav.getparams()

                # Save parameters from the first audio chunk
                if audio_params is None:
                    audio_params = current_params

                # Ensure all audio chunks have compatible formats
                elif (
                    current_params.nchannels != audio_params.nchannels
                    or current_params.sampwidth != audio_params.sampwidth
                    or current_params.framerate != audio_params.framerate
                    or current_params.comptype != audio_params.comptype
                ):
                    raise ValueError('Incompatible audio formats')

                audio_frames.append(
                    wav.readframes(wav.getnframes())
                )

        # Combine all WAV audio frames into one WAV file
        output = io.BytesIO()

        with wave.open(output, 'wb') as combined_wav:
            combined_wav.setnchannels(audio_params.nchannels)
            combined_wav.setsampwidth(audio_params.sampwidth)
            combined_wav.setframerate(audio_params.framerate)
            combined_wav.setcomptype(
                audio_params.comptype,
                audio_params.compname
            )

            combined_wav.writeframes(b''.join(audio_frames))

        return Response(
            content=output.getvalue(),
            media_type='audio/wav'
        )

    except Exception as exc:
        print('Speech synthesis error:', repr(exc), flush=True)
        raise HTTPException(502, 'Speech synthesis unavailable')
