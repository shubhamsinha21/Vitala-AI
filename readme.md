## AI powered health info platform

- a multimodal medical info assistant that brings together curated reference content, external research, conversationsal AI, voice interaction and visual understanding on one go.

1. knowledge grounded answers
2. agent orchaestration
3. voice + image
4. source trace

## Problem statement

- People seeking a health info face a fragmented experience: complex materials, unauthentic online sources anbd limited support for communicating symptoms.

1. Info fragments
2. Uncertain source quality
3. Missing content
4. Slow info discovery
5. Interaction barriers
6. Risk of overconfidence

### Core challenge: 

How can we provide a unified, acessible medical info experience to the user, that retrieves relevant evidence, multiple input formats, and communicates limitations clearly.

### Proposed approach:

1. Ground responses in a knowledge base

- extract and chunk aproved PDF material, create embeddings and retrieve relevant passages from pinecone with page level metadata.

2. Use external research when appropriate
- route requests to tavily when local coverage is insifficient or freshness matters; display source links and different external material.

3. Support multiple input modalities
- accept text, spoken questions, uploaded pics, and camera captures. Return readable answers and optional speech playback.

4. Keep human centred safety boundary
-  describe potential explanations, acknowledge uncertainity, flag urgent symptoms and direct clinical decisions to qualified professionals.

## Flow:

```
User (Text, voice, camera, image)
|
Frontend (HTML, Css , Js)
|
FastAPI (Validation, Session, API)
|
Langgraph (Retrieve, decide, respond)
|
PDF -> Pinecone (Preprocessing, embeddings, similarity search and cited reference passages)
|
Tavily search (external info when refernce is inadequate)
|
GROQ services (language generation, image interpretation, speech recognition, speech analysis)
|
Response to user (plain lang explanation, supporting sources, safety quidance)
```

## Structure

- `app/config.py` — environment and Conda SSL certificate workaround
- `app/knowledge.py` — Pinecone vector retrieval
- `app/agent.py` — LangGraph retrieve → route → Tavily (when needed) → answer
- `app/main.py` — FastAPI, multimodal image observations, Whisper and TTS endpoints
- `ingest.py` — chunk and embed every readable PDF page
- `templates/index.html` — UI
- `static/style.css`, `static/app.js` — styles and browser controls
- `data/medical_book.pdf` — user-supplied reference PDF

## Troubleshooting

- **Connecting / checking**: run `uvicorn` and open `/api/health` first. Check browser console and backend terminal.
- **401**: if `API_TOKEN` is configured, enter it in the UI's API access section. Do not expose this token in a public browser deployment.
- **502**: inspect backend terminal; verify OpenAI/Pinecone keys, Pinecone service availability, embedding dimension and SSL certificate.
- **Camera/microphone**: browser permissions and localhost or HTTPS required.
- **No KB results**: run `python ingest.py` and wait for successful completion; ensure same index and API keys.
- **Tavily**: optional but needed for external fallback. Without its key, external search is disabled.


## Guidelines

```
uv venv ''name of environment''
source .venv/bin/activate

uv add -r requirements.txt

python ingest.py --pdf data/Medical_book.pdf

uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Note - Fastapi needs template folder to access the .html file

Note - Pinecone stores everything in cloud

Note - command to untract file from github

```
git rm --cached todo.md
git add filename
git commit -m 'msg'
git push
```

### memory.db - is a local database and it will get created in our directory.

