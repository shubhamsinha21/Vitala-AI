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
