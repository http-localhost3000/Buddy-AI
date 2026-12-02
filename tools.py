# ============================================================
# tools.py — All the tools (superpowers) your agent can use
# ============================================================
# WHAT: Each function here is a "tool" the agent can call.
#       The agent reads the function name + description and
#       decides ON ITS OWN when to use which tool.
#
# HOW TO ADD A NEW TOOL:
#   1. Write a Python function below
#   2. Add it to the TOOLS dictionary at the bottom
#   3. That's it! The agent will auto-discover it.
# ============================================================

import contextvars
import datetime
import json
import math
import os
import re
import urllib.parse
import requests

_current_user_id: contextvars.ContextVar = contextvars.ContextVar("current_user_id", default=None)
_supabase_client = None


def configure_notes_supabase(client) -> None:
    """Attach the Supabase admin client so chat note tools use the same user-isolated store."""
    global _supabase_client
    _supabase_client = client


def set_current_user_id(user_id):
    """Set the active authenticated user ID for the current request context."""
    return _current_user_id.set(user_id)


def reset_current_user_id(token) -> None:
    """Restore the active user ID context after a request completes."""
    _current_user_id.reset(token)


# ----------------------
# 🧮 TOOL 1: Calculator
# ----------------------
def calculator(expression: str) -> str:
    """
    Evaluate a math expression. Supports +, -, *, /, **, sqrt, sin, cos, etc.
    Example: "2 + 2", "sqrt(144)", "sin(3.14)"
    """
    try:
        cleaned = (
            str(expression)
            .strip()
            .replace("^", "**")
            .replace("×", "*")
            .replace("÷", "/")
            .replace("−", "-")
        )
        cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
        safe_math = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        safe_math.update({"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow})
        result = eval(cleaned, {"__builtins__": {}}, safe_math)
        return json.dumps({"expression": expression, "result": str(result)})
    except Exception as e:
        return json.dumps({"error": f"Could not calculate: {e}"})


# ----------------------
# 🕐 TOOL 2: Date & Time
# ----------------------
def get_current_datetime() -> str:
    """
    Get the current date and time. Useful when user asks "what time is it",
    "what's today's date", etc.
    """
    now = datetime.datetime.now()
    return json.dumps({
        "date": now.strftime("%A, %B %d, %Y"),      # e.g., "Friday, November 29, 2026"
        "time": now.strftime("%I:%M %p"),              # e.g., "07:49 PM"
        "timestamp": now.isoformat(),
    })


# ----------------------
# 🌦️ TOOL 3: Weather
# ----------------------
_WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


def _fetch_open_meteo(city: str) -> str:
    """Primary weather lookup using the free Open-Meteo Geocoding + Forecast APIs."""
    candidates = [city]
    if "," in city:
        candidates.append(city.split(",", 1)[0].strip())

    loc = None
    for query in candidates:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        geo.raise_for_status()
        results = geo.json().get("results")
        if results:
            loc = results[0]
            break

    if not loc:
        raise ValueError(f"City '{city}' not found")

    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": loc["latitude"],
            "longitude": loc["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        },
        timeout=6,
    )
    forecast.raise_for_status()
    cur = forecast.json()["current"]
    temp_c = float(cur["temperature_2m"])
    feels_c = float(cur["apparent_temperature"])
    return json.dumps({
        "city": loc.get("name", city),
        "temperature_c": str(round(temp_c, 1)),
        "temperature_f": str(round(temp_c * 9 / 5 + 32, 1)),
        "feels_like_c": str(round(feels_c, 1)),
        "description": _WMO_CODES.get(cur.get("weather_code"), "Unknown"),
        "humidity": f"{cur['relative_humidity_2m']}%",
        "wind_speed_kmph": str(cur["wind_speed_10m"]),
    })


def _fetch_wttr(city: str) -> str:
    """Secondary fallback weather lookup using wttr.in."""
    response = requests.get(
        f"https://wttr.in/{city}?format=j1",
        timeout=5,
        headers={"User-Agent": "MyAgent/1.0"},
    )
    response.raise_for_status()
    data = response.json()
    current = data["current_condition"][0]
    return json.dumps({
        "city": city,
        "temperature_c": current["temp_C"],
        "temperature_f": current["temp_F"],
        "feels_like_c": current["FeelsLikeC"],
        "description": current["weatherDesc"][0]["value"],
        "humidity": current["humidity"] + "%",
        "wind_speed_kmph": current["windspeedKmph"],
    })


def get_weather(city: str) -> str:
    """
    Get the current weather for any city in the world.
    Uses Open-Meteo as primary with automatic fallback to wttr.in.
    Example: get_weather("Delhi"), get_weather("New York")
    """
    clean_city = str(city).strip(" ?!.")
    try:
        return _fetch_open_meteo(clean_city)
    except Exception:
        try:
            return _fetch_wttr(clean_city)
        except Exception as e:
            return json.dumps({"error": f"Could not fetch weather for '{clean_city}': {e}"})


# ----------------------
# 📖 TOOL 4: Wikipedia
# ----------------------
def _fetch_wiki_summary(title: str):
    """Fetch a Wikipedia REST page summary for an exact or resolved article title."""
    encoded = urllib.parse.quote(title.strip().replace(" ", "_"))
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + encoded
    res = requests.get(url, timeout=6, headers={"User-Agent": "BuddyAI/1.0"})
    if res.status_code == 200:
        data = res.json()
        if data.get("type") != "disambiguation" and data.get("extract"):
            return {
                "title": data.get("title", title),
                "summary": data.get("extract", ""),
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            }
    return None


def search_wikipedia(topic: str) -> str:
    """
    Search Wikipedia and get a summary of any topic, with smart search and fallback.
    Example: search_wikipedia("Python programming language")
    """
    clean_topic = str(topic).strip()
    headers = {"User-Agent": "BuddyAI/1.0"}
    try:
        # 1. Direct REST lookup
        summary = _fetch_wiki_summary(clean_topic)
        if summary:
            return json.dumps(summary)

        # 2. Wikipedia full-text search fallback for partial/misspelled queries
        search_res = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": clean_topic,
                "srlimit": 3,
                "format": "json",
            },
            timeout=6,
            headers=headers,
        )
        if search_res.status_code == 200:
            hits = search_res.json().get("query", {}).get("search", [])
            for hit in hits:
                summary = _fetch_wiki_summary(hit["title"])
                if summary:
                    return json.dumps(summary)

        # 3. DuckDuckGo Instant Answer fallback
        ddg = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": clean_topic, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=6,
            headers=headers,
        )
        if ddg.status_code == 200:
            ddg_data = ddg.json()
            text = ddg_data.get("AbstractText") or ddg_data.get("Answer")
            if text:
                return json.dumps({
                    "title": ddg_data.get("Heading") or clean_topic,
                    "summary": text,
                    "url": ddg_data.get("AbstractURL", ""),
                })

        return json.dumps({"error": f"No article found for '{clean_topic}'"})
    except Exception as e:
        return json.dumps({"error": f"Wikipedia search failed: {e}"})


# ----------------------
# 📝 TOOL 5: Notes
# ----------------------
NOTES_FILE = os.path.join(os.path.dirname(__file__), "notes.json")


def _get_notes_file_for_user(user_id):
    if user_id:
        return os.path.join(os.path.dirname(__file__), f"notes_{user_id}.json")
    return NOTES_FILE


def save_note(title: str, content: str) -> str:
    """
    Save a note with a title and content for the current authenticated user.
    Example: save_note("Shopping List", "Milk, Eggs, Bread")
    """
    user_id = _current_user_id.get()
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if _supabase_client and user_id:
        try:
            existing = (
                _supabase_client.table("notes")
                .select("id")
                .eq("user_id", user_id)
                .eq("title", title)
                .execute()
            )
            if existing.data:
                _supabase_client.table("notes").update({
                    "content": content,
                    "created_at": now_utc,
                }).eq("id", existing.data[0]["id"]).execute()
            else:
                _supabase_client.table("notes").insert({
                    "user_id": user_id,
                    "title": title,
                    "content": content,
                    "created_at": now_utc,
                }).execute()
            return json.dumps({"status": "success", "message": f"Note '{title}' saved!"})
        except Exception:
            pass

    try:
        notes_path = _get_notes_file_for_user(user_id)
        notes = {}
        if os.path.exists(notes_path):
            with open(notes_path, "r") as f:
                notes = json.load(f)

        notes[title] = {
            "content": content,
            "saved_at": datetime.datetime.now().isoformat(),
        }

        with open(notes_path, "w") as f:
            json.dump(notes, f, indent=2)

        return json.dumps({"status": "success", "message": f"Note '{title}' saved!"})
    except Exception as e:
        return json.dumps({"error": f"Could not save note: {e}"})


def read_notes() -> str:
    """
    Read all saved notes for the current authenticated user. Use this when the user asks to see their notes.
    """
    user_id = _current_user_id.get()

    if _supabase_client and user_id:
        try:
            res = (
                _supabase_client.table("notes")
                .select("*")
                .eq("user_id", user_id)
                .order("created_at", desc=True)
                .execute()
            )
            notes_dict = {
                item["title"]: {
                    "content": item["content"],
                    "saved_at": item.get("created_at"),
                }
                for item in (res.data or [])
            }
            return json.dumps({"notes": notes_dict, "total": len(notes_dict)})
        except Exception:
            pass

    try:
        notes_path = _get_notes_file_for_user(user_id)
        if not os.path.exists(notes_path):
            return json.dumps({"notes": {}, "total": 0, "message": "No notes saved yet."})

        with open(notes_path, "r") as f:
            notes = json.load(f)

        return json.dumps({"notes": notes, "total": len(notes)})
    except Exception as e:
        return json.dumps({"error": f"Could not read notes: {e}"})


# ============================================================
# 📋 TOOL REGISTRY — Maps tool names to their functions
# ============================================================
# The agent uses this to find and execute tools.
# To add a new tool: just add it here!

TOOLS = {
    "calculator": calculator,
    "get_current_datetime": get_current_datetime,
    "get_weather": get_weather,
    "search_wikipedia": search_wikipedia,
    "save_note": save_note,
    "read_notes": read_notes,
}

# Standard OpenAI / Groq tool schemas
OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate mathematical expressions. Supports +, -, *, /, **, sqrt, sin, cos.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Mathematical expression, e.g. '2 + 2' or 'sqrt(144)'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for any city in the world.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Delhi', 'New York'"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": "Search Wikipedia and get a factual summary of any topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Topic or concept to look up"}
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a personal note with a title and content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Title of note"},
                    "content": {"type": "string", "description": "Text content of note"}
                },
                "required": ["title", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": "Read all saved notes.",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]
