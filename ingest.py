import argparse
import hashlib
from pathlib import Path
import fitz
from app.knowledge import ensure_index, embed

# chunking of data
def chunks(text, size=1100, overlap=100):
    text = ' '.join(text.split())
    step = size-overlap
    return [text[i:i+size] for i in range(0, len(text), step) if len(text[i:i+size]) > 80]
