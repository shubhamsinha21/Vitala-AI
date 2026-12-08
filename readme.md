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

## Structure:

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

## Guidelines

```
uv venv ''name of environment''
source .venv/bin/activate

uv add -r requirements.txt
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

