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
    text: str = Field(min_length=1, max_length=200)
    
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


def inspect_image(data: str) -> str:
    """
    Validate, resize and analyze an uploaded image using Groq Vision.

    - Accepts JPEG, PNG and WebP.
    - Enforces a 5 MB original image limit.
    - Resizes images exceeding 30 million pixels.
    - Preserves aspect ratio and image orientation.
    """

    # 1. Validate the data URL
    if not data or "," not in data:
        raise HTTPException(400, "Invalid image data")

    try:
        header, payload = data.split(",", 1)
        mime_type = header.split(";")[0].replace("data:", "").lower()

        allowed_types = {
            "image/jpeg",
            "image/png",
            "image/webp"
        }

        if mime_type not in allowed_types:
            raise HTTPException(400, "Unsupported image format")

        # 2. Check encoded size before decoding
        if len(payload) > 7_000_000:
            raise HTTPException(400, "Image exceeds 5 MB")

        image_bytes = base64.b64decode(payload, validate=True)

        if len(image_bytes) > 5 * 1024 * 1024:
            raise HTTPException(400, "Image exceeds 5 MB")

        # 3. Open and validate image
        with Image.open(io.BytesIO(image_bytes)) as original:
            original.verify()

        with Image.open(io.BytesIO(image_bytes)) as original:
            # Apply EXIF orientation before checking dimensions
            image = ImageOps.exif_transpose(original)
            image.load()

            # Convert to RGB for JPEG output
            image = image.convert("RGB")

            # 4. Resize if image exceeds Groq's pixel limit
            max_pixels = 30_000_000

            width, height = image.size
            total_pixels = width * height

            if total_pixels > max_pixels:
                scale = (max_pixels / total_pixels) ** 0.5

                new_width = max(1, int(width * scale))
                new_height = max(1, int(height * scale))

                image = image.resize(
                    (new_width, new_height),
                    Image.Resampling.LANCZOS
                )

            # 5. Encode the processed image as JPEG
            output = io.BytesIO()

            image.save(
                output,
                format="JPEG",
                quality=90,
                optimize=True
            )

            processed_bytes = output.getvalue()

        encoded_image = base64.b64encode(
            processed_bytes
        ).decode("utf-8")

        image_url = f"data:image/jpeg;base64,{encoded_image}"

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            400,
            "Invalid, corrupted or unsupported image"
        )

    # 6. Send the processed image to Groq Vision
    try:
        vision_llm = ChatGroq(
            model=settings.groq_vision_model,
            api_key=settings.groq_api_key,
            timeout=45,
            max_retries=1
        )

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Analyze this medical image carefully. "
                        "Describe only visible observations and relevant "
                        "features. Do not provide a definitive diagnosis. "
                        "Mention limitations and recommend professional "
                        "medical evaluation where appropriate."
                    )
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                }
            ]
        )

        result = vision_llm.invoke([message])

        return result.content or ""

    except Exception as exc:
        print("Vision analysis error:", repr(exc), flush=True)

        raise HTTPException(
            502,
            "Image analysis service unavailable"
        )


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
        # Groq Orpheus English TTS
        speech = Groq(
            api_key=settings.groq_api_key,
            timeout=45
        ).audio.speech.create(
            model='canopylabs/orpheus-v1-english',
            voice='troy',
            input=text,
            response_format='wav'
        )

        return Response(
            content=speech.content,
            media_type='audio/wav'
        )

    except Exception as exc:
        print('Speech synthesis error:', repr(exc), flush=True)
        raise HTTPException(502, 'Speech synthesis unavailable')

