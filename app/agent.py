from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from tavily import TavilyClient
import sqlite3 # it will be used as State Memory
from langgraph.checkpoint.sqlite import SqliteSaver
