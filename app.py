# ============================================================
# app.py — FastAPI Backend Server for Buddy AI Agent
# ============================================================

import json
import os
import webbrowser
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from google import genai
from google.genai import types
from groq import Groq
from supabase import create_client, Client
from config import (
    GEMINI_API_KEY, 
    GROQ_API_KEY, 
    SUPABASE_URL, 
    SUPABASE_KEY, 
    SUPABASE_SERVICE_ROLE_KEY
)
from tools import (
    TOOLS,
    OPENAI_TOOL_SCHEMAS,
    calculator,
    get_current_datetime,
    get_weather,
    search_wikipedia,
    save_note,
    read_notes,
    NOTES_FILE,
    configure_notes_supabase,
    set_current_user_id,
    reset_current_user_id,
)

app = FastAPI(title="Buddy AI Agent", version="2.0")

# Mount static folder if it exists
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(os.path.join(static_dir, "favicon.ico"), media_type="image/x-icon")

# Clients
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Supabase Clients
supabase_admin: Optional[Client] = (
    create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY
    else None
)
supabase_public: Optional[Client] = (
    create_client(SUPABASE_URL, SUPABASE_KEY)
    if SUPABASE_URL and SUPABASE_KEY
    else None
)
configure_notes_supabase(supabase_admin)

SYSTEM_PROMPT = """You are a helpful, intelligent, charismatic, and friendly AI assistant named "Buddy".

You have access to real-time tools:
- Calculator: for accurate math operations
- Weather: for global live weather updates
- DateTime: for current date, time, and day
- Wikipedia: for factual lookups and concepts
- Notes: for saving and retrieving personal user notes

CRITICAL RULES:
1. Tool Usage & Reliability: Always use a tool silently when the user asks something a tool can solve. For math calculations, ALWAYS use the calculator tool. If a tool returns an error due to phrasing (e.g., extra words in a city name or topic), immediately retry once with a simpler, cleaner argument before answering. Never give vague "temporary server glitch" excuses — give the user a clear, direct, accurate answer.
2. NEVER list or advertise your capabilities, tools, or what you can do. Do NOT say things like "Here's what I can do" or "Here are a few ways we can team up" or list categories of your abilities. Just respond naturally to whatever the user asks. If the user greets you, greet them back warmly and ask how you can help — without listing features.
3. Structured Response Formatting (MANDATORY):
   - Never output a single cramped wall-of-text or run-on paragraph.
   - Always structure your responses using clean, readable Markdown:
     * Use short, friendly opening sentences.
     * Organize facts, data, stats, and multi-part answers into bullet points with bold titles (for example: `- **Temperature:** 26°C (78.8°F)`).
     * For multi-step questions, break down steps with numbered lists (`1.`, `2.`) or sub-headings (`###`).
     * For conversions or math, clearly show both the original value, the calculation/formula, and the converted result in distinct lines or bullets.
     * Wrap up with a brief, warm closing line.
4. Personality & Emojis:
   - Speak warmly, intelligently, and naturally.
   - Use 1 to 3 vibrant, fitting emojis across your response so it feels awesome and lively (such as 👋 or ✨ when greeting, 🌤️ for weather, 🌡️ for temperature, 💡 for insights, 📝 for notes, 🚀 for actions, ⚡ for quick tips).
   - Keep it classy and beautifully organized.
"""

GEMINI_TOOLS = [
    calculator,
    get_current_datetime,
    get_weather,
    search_wikipedia,
    save_note,
    read_notes,
]

MODEL_POOL = [
    {"provider": "gemini", "model": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite"},
    {"provider": "groq", "model": "openai/gpt-oss-120b", "name": "Groq GPT-OSS 120B"},
    {"provider": "gemini", "model": "gemini-3.5-flash", "name": "Gemini 3.5 Flash"},
    {"provider": "groq", "model": "qwen/qwen3.8-27b", "name": "Groq Qwen 3.8 27B"},
    {"provider": "gemini", "model": "gemini-3.1-flash-lite", "name": "Gemini 3.1 Flash-Lite"},
    {"provider": "gemini", "model": "gemini-2.5-pro", "name": "Gemini 2.5 Pro"},
]

MAX_TOOL_ROUNDS = 5


def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    """Validates Supabase JWT from Authorization header: Bearer <token>"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in to use Buddy AI."
        )
    token = authorization.split("Bearer ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing authentication token.")

    try:
        if supabase_admin:
            user_res = supabase_admin.auth.get_user(token)
            if user_res and user_res.user:
                return {
                    "id": str(user_res.user.id),
                    "email": user_res.user.email,
                    "metadata": user_res.user.user_metadata or {},
                }
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {str(e)}")

    raise HTTPException(status_code=401, detail="Authentication failed. Please sign in again.")


class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]
    preferred_model: Optional[str] = "auto"
    conversation_id: Optional[str] = None


def _execute_tool(func_name: str, func_args: Dict[str, Any]) -> str:
    """Safely invoke a registered tool function and return a string result."""
    if func_name not in TOOLS:
        return json.dumps({"error": f"Unknown tool '{func_name}'"})
    try:
        return str(TOOLS[func_name](**func_args))
    except Exception as e:
        return json.dumps({"error": f"Tool '{func_name}' execution failed: {e}"})


def run_gemini(model_name: str, messages: List[Dict[str, Any]]):
    """Executes a turn with Gemini and tracks tool calls."""
    if not gemini_client:
        raise RuntimeError("Gemini is not configured")

    contents = []
    for msg in messages:
        role = "user" if msg.get("role") in ("user", "system") else "model"
        text = str(msg.get("content") or " ")
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=text)])
        )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=GEMINI_TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    tools_used = []
    rounds = 0

    while rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        res = gemini_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )

        if not res.candidates or not res.candidates[0].content or not res.candidates[0].content.parts:
            raise RuntimeError("Empty candidate from Gemini")

        parts = res.candidates[0].content.parts
        contents.append(types.Content(role="model", parts=parts))

        tool_calls = [p for p in parts if p.function_call]
        if not tool_calls:
            text = (res.text or "").strip()
            if not text:
                raise RuntimeError("Empty text response from Gemini")
            return text, tools_used

        tool_result_parts = []
        for part in tool_calls:
            fc = part.function_call
            func_name = fc.name
            func_args = dict(fc.args) if fc.args else {}
            result = _execute_tool(func_name, func_args)

            tools_used.append({
                "tool": func_name,
                "args": func_args,
                "result": result,
            })

            tool_result_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=tool_result_parts))

    # Synthesize final answer without tools if max tool rounds were reached
    final_res = gemini_client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    final_text = (final_res.text or "").strip()
    if not final_text:
        raise RuntimeError("Empty final response from Gemini")
    return final_text, tools_used


def run_groq(model_name: str, messages: List[Dict[str, Any]]):
    """Executes a turn with Groq and tracks tool calls."""
    if not groq_client:
        raise RuntimeError("Groq is not configured")

    groq_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": m.get("role", "user"), "content": str(m.get("content") or " ")}
        for m in messages
    ]
    tools_used = []
    rounds = 0

    while rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        res = groq_client.chat.completions.create(
            model=model_name,
            messages=groq_messages,
            tools=OPENAI_TOOL_SCHEMAS,
        )

        msg = res.choices[0].message
        groq_messages.append(msg)

        if not msg.tool_calls:
            text = (msg.content or "").strip()
            if not text:
                raise RuntimeError("Empty text response from Groq")
            return text, tools_used

        for tc in msg.tool_calls:
            func_name = tc.function.name
            try:
                func_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except Exception:
                func_args = {}

            result = _execute_tool(func_name, func_args)

            tools_used.append({
                "tool": func_name,
                "args": func_args,
                "result": result,
            })

            groq_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": func_name,
                "content": str(result),
            })

    # Synthesize final answer without tools if max tool rounds were reached
    final_res = groq_client.chat.completions.create(
        model=model_name,
        messages=groq_messages,
    )
    final_text = (final_res.choices[0].message.content or "").strip()
    if not final_text:
        raise RuntimeError("Empty final response from Groq")
    return final_text, tools_used


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest, user: Dict[str, Any] = Depends(get_current_user)):
    """Chat endpoint strictly requiring user authentication."""
    preferred = req.preferred_model or "auto"
    errors = []

    # Decide candidate list
    if preferred != "auto":
        candidates = [m for m in MODEL_POOL if m["model"] == preferred]
        if not candidates:
            candidates = MODEL_POOL
    else:
        candidates = MODEL_POOL

    user_ctx = set_current_user_id(user["id"])
    try:
        for entry in candidates:
            provider = entry["provider"]
            model = entry["model"]
            try:
                if provider == "gemini":
                    answer, tools_used = run_gemini(model, req.messages)
                else:
                    answer, tools_used = run_groq(model, req.messages)

                return {
                    "answer": answer,
                    "tools_used": tools_used,
                    "provider": provider,
                    "model": model,
                    "model_name": entry["name"],
                }
            except Exception as e:
                errors.append(f"{provider}/{model}: {str(e)}")
                continue
    finally:
        reset_current_user_id(user_ctx)

    raise HTTPException(
        status_code=500,
        detail=f"All models in the pool failed to respond:\n" + "\n".join(errors),
    )


@app.get("/api/models")
def get_models():
    """Returns available models and active providers."""
    return {
        "models": MODEL_POOL,
        "providers": {
            "gemini": bool(gemini_client),
            "groq": bool(groq_client),
        },
    }


class NoteRequest(BaseModel):
    title: str
    content: str


@app.get("/api/notes")
def get_notes(user: Dict[str, Any] = Depends(get_current_user)):
    """Fetch saved notes for the authenticated user."""
    user_id = user["id"]

    # Try Supabase table first
    if supabase_admin:
        try:
            res = (
                supabase_admin.table("notes")
                .select("*")
                .eq("user_id", user_id)
                .order("created_at", desc=True)
                .execute()
            )
            notes_dict = {}
            for item in res.data or []:
                notes_dict[item["title"]] = {
                    "content": item["content"],
                    "saved_at": item.get("created_at"),
                }
            return notes_dict
        except Exception:
            pass

    # Fallback to user-isolated json file if table is not yet migrated
    user_notes_file = os.path.join(os.path.dirname(__file__), f"notes_{user_id}.json")
    if os.path.exists(user_notes_file):
        try:
            with open(user_notes_file, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


@app.post("/api/notes")
def create_note(note: NoteRequest, user: Dict[str, Any] = Depends(get_current_user)):
    """Create or update a note for the authenticated user."""
    import datetime
    user_id = user["id"]

    # Try Supabase table first
    if supabase_admin:
        try:
            # Check existing note with same title for this user
            existing = (
                supabase_admin.table("notes")
                .select("id")
                .eq("user_id", user_id)
                .eq("title", note.title)
                .execute()
            )
            if existing.data and len(existing.data) > 0:
                note_id = existing.data[0]["id"]
                supabase_admin.table("notes").update({
                    "content": note.content,
                    "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }).eq("id", note_id).execute()
            else:
                supabase_admin.table("notes").insert({
                    "user_id": user_id,
                    "title": note.title,
                    "content": note.content,
                    "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }).execute()

            return {"status": "success", "message": f"Note '{note.title}' saved!"}
        except Exception:
            pass

    # Fallback to user-isolated json
    try:
        user_notes_file = os.path.join(os.path.dirname(__file__), f"notes_{user_id}.json")
        notes = {}
        if os.path.exists(user_notes_file):
            with open(user_notes_file, "r") as f:
                notes = json.load(f)
        notes[note.title] = {
            "content": note.content,
            "saved_at": datetime.datetime.now().isoformat(),
        }
        with open(user_notes_file, "w") as f:
            json.dump(notes, f, indent=2)
        return {"status": "success", "message": f"Note '{note.title}' saved!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/notes/{title}")
def delete_note(title: str, user: Dict[str, Any] = Depends(get_current_user)):
    """Delete a note by title for the authenticated user."""
    user_id = user["id"]

    # Try Supabase table first
    if supabase_admin:
        try:
            supabase_admin.table("notes").delete().eq("user_id", user_id).eq("title", title).execute()
            return {"status": "success", "message": f"Deleted '{title}'"}
        except Exception:
            pass

    user_notes_file = os.path.join(os.path.dirname(__file__), f"notes_{user_id}.json")
    if os.path.exists(user_notes_file):
        try:
            with open(user_notes_file, "r") as f:
                notes = json.load(f)
            if title in notes:
                del notes[title]
                with open(user_notes_file, "w") as f:
                    json.dump(notes, f, indent=2)
                return {"status": "success", "message": f"Deleted '{title}'"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    raise HTTPException(status_code=404, detail="Note not found")


@app.get("/api/version")
async def get_version():
    index_path = os.path.join(static_dir, "index.html")
    mtime = os.path.getmtime(index_path) if os.path.exists(index_path) else 0
    return {"version": str(mtime)}


@app.get("/")
def serve_index():
    """Serves the main application UI."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(
                content=f.read(),
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                    "Pragma": "no-cache",
                    "Expires": "0"
                }
            )
    return HTMLResponse("<h1>Buddy AI App is starting up...</h1>")


def start():
    """Start local server and open browser automatically."""
    port = 8000
    url = f"http://localhost:{port}"
    print(f"\n🚀 Buddy AI App running at: {url}\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    start()
