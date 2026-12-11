"""Configuration centrale du projet."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

# Dossiers
RAW_DIR = PROJECT_DIR / "data" / "raw"          # documents téléchargés (PDF, Excel, CSV)
DB_DIR = PROJECT_DIR / "data" / "chroma_db"     # base vectorielle (créée par ingest.py)
COLLECTION_NAME = "emploi_maroc"

# LLM (Gemini, gratuit)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Embeddings (locaux)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")

# Découpage en chunks (en mots)
CHUNK_WORDS = 220
CHUNK_OVERLAP = 40

# Retrieval
TOP_K = 6

# Sécurité : limite de lignes lues par fichier tabulaire
MAX_ROWS_PER_TABLE = 30000
