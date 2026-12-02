# ============================================================
# config.py — Safe API Configuration for Multi-Model Support
# ============================================================

import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

if not GEMINI_API_KEY and not GROQ_API_KEY:
    raise ValueError(
        "❌ Neither GEMINI_API_KEY nor GROQ_API_KEY was found in your .env file.\n"
        "   Please provide at least one API key."
    )
