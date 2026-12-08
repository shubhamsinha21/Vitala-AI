# Vitala AI

### AI-Powered Medical Knowledge & Health Information Assistant

**Understand Health. Explore Knowledge. Make Informed Decisions.**

Vitala AI is an AI-powered medical knowledge assistant designed to help
users explore health-related information through conversational AI,
document-based retrieval, web search, and multimodal interactions.

The project combines Large Language Models (LLMs), Retrieval-Augmented
Generation (RAG), vector search, and voice and image capabilities to
create an interactive medical information experience.

> **Project Status:** Local development and portfolio demonstration. Not
> publicly deployed.

------------------------------------------------------------------------

## 🎥 Project Demo

Watch Vitala AI in action:

[![Vitala AI Demo](docs/images/vitala-demo-thumbnail.png)](YOUR_YOUTUBE_VIDEO_URL)

**[▶ Watch Full Demo](YOUR_YOUTUBE_VIDEO_URL)**

## 🖼️ Application Screenshots

### 1. Main Chat Interface
![Vitala AI Chat Interface](docs/images/vitala-chat.png)

### 2. Image Analysis
![Vitala AI Image Analysis](docs/images/vitala-image-analysis.png)

### 3. Voice Interaction
![Vitala AI Voice Interaction](docs/images/vitala-voice.png)

## Overview

Finding reliable and understandable medical information can be
challenging. Vitala AI aims to make exploring medical knowledge more
accessible through a conversational interface.

Users can ask health-related questions, explore information from an
indexed medical reference, retrieve relevant web information, upload
medical-related images for visual descriptions, and interact using
voice.

Vitala AI is an educational information assistant. It does not replace
professional medical advice, diagnosis, or treatment.

## Key Features

### 1. AI-Powered Conversational Chat

-   Ask health-related questions using natural language.
-   Receive contextual responses through an LLM-powered conversational
    workflow.
-   Maintain conversational context through chat history.
-   Use persistent conversation checkpointing.

### 2. Retrieval-Augmented Generation (RAG)

-   Retrieve relevant information from an indexed medical reference.
-   Generate responses using retrieved document context.
-   Store and search document embeddings using Pinecone.
-   Display source references, including PDF page information.

### 3. Web Search Integration

-   Retrieve additional information through Tavily.
-   Use web search when the agent determines that external information
    is useful.
-   Include relevant source URLs in responses.

### 4. Image Understanding

-   Upload medical-related images in PNG, JPEG, or WebP format.
-   Capture images through the device camera.
-   Resize images before processing to meet model input constraints.
-   Generate objective descriptions of visible medical-relevant features
    using a vision-capable model.

### 5. Voice Input

-   Record audio directly through the browser microphone.
-   Convert speech into text using Groq Whisper.
-   Use the transcribed text as a chat query.

### 6. Text-to-Speech

-   Convert AI-generated responses into speech.
-   Generate audio using Groq Orpheus TTS.
-   Split longer responses into smaller chunks before generating and
    combining audio.

### 7. Interactive Web Interface

-   Modern dark-themed interface.
-   Responsive chat experience.
-   Image preview and removal.
-   Camera capture.
-   Voice recording and playback.
-   Source display alongside responses.

------------------------------------------------------------------------

## Technology Stack

```

  Component                    Technology
  ---------------------------- -------------------------------------------------
  Backend                      Python, FastAPI
  Frontend                     HTML, CSS, JavaScript
  AI Orchestration             LangGraph
  Chat Model                   Groq -- `openai/gpt-oss-20b`
  Vision Model                 Groq -- `qwen/qwen3.8-27b`
  LLM Integration              LangChain Groq
  Vector Database              Pinecone
  Embedding Model              `intfloat/multilingual-e5-small`
  Web Search                   Tavily
  Speech Recognition           Groq Whisper -- `whisper-large-v3`
  Text-to-Speech               Groq Orpheus -- `canopylabs/orpheus-v1-english`
  Conversation Checkpointing   SQLite
  Image Processing             Pillow
  Data Validation              Pydantic

------------------------------------------------------------------------

```

## System Architecture

Vitala AI follows an agent-based workflow orchestrated through
LangGraph.

### High-Level Workflow

1.  User submits a question through the web interface.
2.  FastAPI receives and validates the request.
3.  The request is passed to the LangGraph agent workflow.
4.  The agent determines the appropriate processing path.
5.  Relevant medical information is retrieved from Pinecone when
    required.
6.  Tavily can be used to retrieve additional web information.
7.  Uploaded images can be processed through the vision model.
8.  The LLM generates a contextual response.
9.  The backend returns the response and available source references to
    the frontend.

### Additional Processing Flows

**Voice input:**

Browser microphone → Audio upload → Groq Whisper → Transcribed text →
Chat workflow

**Text-to-speech:**

AI response → Text chunking → Groq Orpheus TTS → WAV audio merging →
Browser playback

**Image understanding:**

Image upload / Camera capture → Image validation and resizing → Vision
model → Visual description → Chat workflow

------------------------------------------------------------------------

## Project Structure

``` text
## 📁 Project Structure

```text
Vitala-AI/
│
├── .venv/                       # Virtual environment
│
├── app/                         # Core application package
│   ├── __init__.py
│   ├── agent.py                 # AI agent and LangGraph workflow
│   ├── config.py                # Application configuration
│   ├── knowledge.py             # Medical knowledge retrieval
│   └── main.py                  # FastAPI application and API endpoints
│
├── data/                        # Medical knowledge source documents
│   └── Medical_book.pdf
│
├── docs/                        # Project documentation and visuals
│   ├── images/                  # Application screenshots and images
│   └── workflow.png             # Agent workflow diagram
│
├── static/                      # Frontend static assets
│   ├── app.js                   # Frontend JavaScript
│   ├── style.css                # Application styling
│   ├── vitala-icon.png          # Application icon
│   └── vitala-logo.png          # Application logo
│
├── templates/
│   └── index.html               # Main frontend interface
│
├── .env                         # Environment variables and API credentials
├── .gitignore                   # Git ignored files configuration
├── .python-version              # Python version configuration
├── ingest.py                    # Medical document ingestion script
├── medical_memory...            # SQLite database files
├── pyproject.toml               # Project dependencies and configuration
├── README.md                    # Project documentation
├── requirements.txt             # Python requirements
├── test.py                      # Tests
├── todo.md                      # Project TODO list
└── uv.lock                      # Locked dependency versions
```

*The structure above is illustrative. Keep the actual filenames and
folders in your repository.*

------------------------------------------------------------------------

## Installation & Local Setup

### Prerequisites

-   Python
-   uv package manager
-   Groq API account
-   Pinecone account
-   Tavily API account

### 1. Clone the Repository

``` bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Vitala-AI
```

### 2. Install Dependencies

``` bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root.

``` env
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key

API_TOKEN=your_custom_vitala_access_token

PINECONE_INDEX=agentic-medical-chatbot
```

Use the actual variable names configured in your application.

**Important:** - `GROQ_API_KEY` authenticates requests to Groq. -
`PINECONE_API_KEY` authenticates requests to Pinecone. -
`TAVILY_API_KEY` authenticates requests to Tavily. - `API_TOKEN` is a
custom access token created for the Vitala AI backend.

The API token entered in the application interface must match the
`API_TOKEN` configured in `.env`.

Never commit your actual `.env` file or expose API credentials in the
frontend.

### 4. Run the Application

For an application located at `app/main.py`, run:

``` bash
uv run uvicorn app.main:app --reload
```

If your entry-point location differs, adjust the Uvicorn module path
accordingly.

### 5. Open Vitala AI

Visit:

``` text
http://127.0.0.1:8000
```

Enter your configured Vitala AI access token in the API access field and
start interacting with the assistant.

------------------------------------------------------------------------

## API Endpoints

  Method   Endpoint            Purpose
  -------- ------------------- --------------------------------------------
  GET      `/`                 Serves the web application
  GET      `/app/health`       Checks application configuration
  POST     `/api/chat`         Processes chat queries and optional images
  POST     `/api/transcribe`   Converts uploaded audio into text
  POST     `/api/speak`        Generates speech from text

Protected API endpoints use backend token verification.

------------------------------------------------------------------------

## Medical Safety & Limitations

Vitala AI is intended for educational and informational purposes.

-   It is not a medical diagnostic system.
-   It does not replace qualified healthcare professionals.
-   Image descriptions are limited to objectively visible features and
    should not be interpreted as diagnoses.
-   AI-generated responses may contain inaccuracies or incomplete
    information.
-   Users should consult qualified medical professionals for diagnosis
    and treatment decisions.
-   For urgent or emergency symptoms, users should seek immediate
    medical assistance.

------------------------------------------------------------------------


## Security & Project Access

This project is currently intended for local execution and controlled
portfolio demonstrations.

-   API credentials are stored in environment variables.
-   The backend validates the application's custom access token.
-   The repository should not contain `.env`
-   The application is not intended to be publicly accessible at this
    stage.
-   Free-tier API quotas are used for development and demonstration.

**Note:** A frontend token field is not a substitute for
production-grade authentication. This setup is intended for controlled
local demonstrations, not public deployment.

------------------------------------------------------------------------

## Portfolio Demonstration

Vitala AI is being developed as a practical AI engineering project to
demonstrate the integration of:

-   LLM-powered applications
-   Agent orchestration with LangGraph
-   Retrieval-Augmented Generation
-   Vector databases and semantic search
-   Multimodal AI and vision processing
-   Speech-to-text and text-to-speech
-   Backend API development
-   Interactive frontend development
-   Environment-based configuration and API security

A demonstration video will be included in this repository to showcase
the application's major features and user experience.

**Demo Video:** Add your GitHub-hosted video or demonstration link here.

------------------------------------------------------------------------


**A couple of important notes:**
- `Medical_book.pdf` and the `medical_memory...` filenames are shortened in your screenshot, so confirm their exact names before finalizing those entries.
- `.env` and `.venv/` should be excluded from GitHub. Never upload your API keys or credentials.
- Keep your demo screenshots inside `docs/images/` and reference them in the Demo section using paths such as `docs/images/vitala-chat.png`.


## Disclaimer

Vitala AI is an independent educational AI project. It is not affiliated
with any hospital, healthcare institution, or medical authority.

The information generated by this application is not a substitute for
professional medical advice, diagnosis, or treatment.

------------------------------------------------------------------------

**Vitala AI --- Understand Health. Explore Knowledge. Make Informed
Decisions.**
