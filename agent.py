# ============================================================
# agent.py — True Multi-Provider AI Agent (Gemini + Groq)
# ============================================================
#
# ARCHITECTURE:
#   Maintains a unified conversation history across multiple
#   competing AI providers (Google Gemini & Groq/Llama).
#   If any model or provider fails or throttles, the agent
#   automatically switches providers without dropping context.
# ============================================================

import json
import sys
import textwrap
from google import genai
from google.genai import types
from groq import Groq
from config import GEMINI_API_KEY, GROQ_API_KEY
from tools import (
    TOOLS,
    OPENAI_TOOL_SCHEMAS,
    calculator,
    get_current_datetime,
    get_weather,
    search_wikipedia,
    save_note,
    read_notes,
)


def p(text=""):
    """Print with immediate flush."""
    print(text, flush=True)


# ---- Initialize Clients ----
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# ---- System Instructions ----
SYSTEM_PROMPT = """You are a helpful and polite AI assistant named "Buddy".

You have access to tools:
- Calculator: for mathematical expressions
- Weather: to check weather in any city
- DateTime: to get current date and time
- Wikipedia: to look up factual information or definitions
- Notes: to save and read notes

RULES:
1. Always use a tool when the user asks something a tool can answer.
2. Be friendly, concise, and structured.
3. For math, ALWAYS use the calculator tool.
4. NEVER list or advertise your capabilities, tools, or what you can do. Do NOT say things like "Here's what I can do" or "Here are a few ways we can team up" or list categories of your abilities. Just respond naturally to whatever the user asks. If the user greets you, greet them back warmly and ask how you can help — without listing features.
"""

# Native Gemini tool functions
GEMINI_TOOLS = [
    calculator,
    get_current_datetime,
    get_weather,
    search_wikipedia,
    save_note,
    read_notes,
]

# ---- Multi-Provider Model Pool ----
# Prioritized failover pool across Google Gemini & Groq
MODEL_POOL = [
    # --- Google Gemini Tier ---
    {"provider": "gemini", "model": "gemini-3.5-flash-lite"},
    {"provider": "gemini", "model": "gemini-3.5-flash"},
    {"provider": "gemini", "model": "gemini-3.6-flash"},
    {"provider": "gemini", "model": "gemini-3.7-flash"},
    {"provider": "gemini", "model": "gemini-3.8-flash"},
    {"provider": "gemini", "model": "gemini-2.5-pro"},
    {"provider": "gemini", "model": "gemini-3.1-flash-lite"},

    # --- Groq Failover Tier ---
    {"provider": "groq", "model": "openai/gpt-oss-120b"},
    {"provider": "groq", "model": "qwen/qwen3.8-27b"},
]

MAX_TOOL_ROUNDS = 5
LINE_WIDTH = 65


def format_response(text):
    """Format and wrap response lines neatly."""
    lines = text.strip().split("\n")
    wrapped_lines = []
    for line in lines:
        if line.strip():
            wrapped_lines.append(
                textwrap.fill(line, width=LINE_WIDTH, subsequent_indent="           ")
            )
        else:
            wrapped_lines.append("")
    return "\n           ".join(wrapped_lines)


def show_header():
    """Display clean startup banner."""
    p()
    p("  +-----------------------------------------+")
    p("  |         BUDDY - Your AI Agent           |")
    p("  |       Type 'quit' to exit               |")
    p("  +-----------------------------------------+")
    p()


# ============================================================
# 🔄 PROVIDER HANDLERS
# ============================================================

def execute_gemini_turn(model_name, canonical_messages):
    """Executes a turn using Google Gemini."""
    if not gemini_client:
        raise RuntimeError("Gemini client not configured")

    # Convert canonical messages to Gemini Content objects
    contents = []
    for msg in canonical_messages:
        role = "user" if msg["role"] in ("user", "system") else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=GEMINI_TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    rounds = 0
    while rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        res = gemini_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )

        parts = res.candidates[0].content.parts
        contents.append(types.Content(role="model", parts=parts))

        tool_calls = [p for p in parts if p.function_call]
        if not tool_calls:
            # Final text ready
            return res.text or ""

        tool_result_parts = []
        for part in tool_calls:
            fc = part.function_call
            func_name = fc.name
            func_args = dict(fc.args) if fc.args else {}

            if func_name in TOOLS:
                result = TOOLS[func_name](**func_args)
            else:
                result = f"Error: Unknown tool '{func_name}'"

            tool_result_parts.append(
                types.Part.from_function_response(
                    name=func_name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=tool_result_parts))

    return res.text or ""


def execute_groq_turn(model_name, canonical_messages):
    """Executes a turn using Groq (OpenAI-compatible)."""
    if not groq_client:
        raise RuntimeError("Groq client not configured")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(canonical_messages)

    rounds = 0
    while rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        res = groq_client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=OPENAI_TOOL_SCHEMAS,
        )

        msg = res.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content or ""

        for tc in msg.tool_calls:
            func_name = tc.function.name
            try:
                func_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except Exception:
                func_args = {}

            if func_name in TOOLS:
                result = TOOLS[func_name](**func_args)
            else:
                result = f"Error: Unknown tool '{func_name}'"

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": func_name,
                "content": str(result),
            })

    return msg.content or ""


def process_turn_with_failover(canonical_messages, start_idx):
    """Tries models across providers until one successfully responds."""
    errors = []
    for i in range(len(MODEL_POOL)):
        idx = (start_idx + i) % len(MODEL_POOL)
        item = MODEL_POOL[idx]
        provider = item["provider"]
        model = item["model"]

        try:
            if provider == "gemini":
                answer = execute_gemini_turn(model, canonical_messages)
            elif provider == "groq":
                answer = execute_groq_turn(model, canonical_messages)
            else:
                continue

            return answer, idx
        except Exception as e:
            errors.append(f"{provider}:{model} ({type(e).__name__})")
            continue

    raise RuntimeError("All providers in pool failed:\n" + "\n".join(errors))


# ============================================================
# 🚀 MAIN LOOP
# ============================================================

def run_agent():
    """Main conversational loop."""
    show_header()

    active_idx = 0
    # Canonical memory shared across both providers
    history = []

    while True:
        try:
            user_input = input("  You    > ").strip()
        except (EOFError, KeyboardInterrupt):
            p("\n  Goodbye!\n")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "bye", "q"):
            p("\n  Goodbye! See you next time.\n")
            break

        # Save to shared history
        history.append({"role": "user", "content": user_input})

        p("  Buddy  > Thinking...")

        try:
            answer, active_idx = process_turn_with_failover(history, active_idx)

            if answer:
                # Save assistant answer to shared history
                history.append({"role": "assistant", "content": answer})
                formatted = format_response(answer)
                p(f"\r  Buddy  > {formatted}\n")
            else:
                p("\r  Buddy  > (Received an empty response, please try again)\n")

        except Exception as e:
            p(f"\r  Buddy  > [Error: {e}]\n")
            if history and history[-1]["role"] == "user":
                history.pop()


if __name__ == "__main__":
    run_agent()
