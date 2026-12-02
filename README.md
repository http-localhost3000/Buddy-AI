# 🤖 Buddy AI — Multi-Model AI Agent with Modern UI

A multi-provider AI agent powered by **Google Gemini** & **Groq (Meta Llama/Qwen)**, equipped with real-time tool calling, cross-cloud automatic failover, and a sleek web UI.

---

## 🌟 Key Features

- **🌐 Modern Web App UI**: Dark-mode glassmorphic interface inspired by Claude and ChatGPT.
- **⚡ Multi-Cloud Architecture**: Automatically fails over between **Google Gemini** and **Groq** if any provider experiences rate limits or high demand.
- **🔧 Built-in Agent Tools**:
  - 🧮 **Calculator**: Safe mathematical expression evaluator
  - 🌦️ **Weather**: Real-time global weather via `wttr.in`
  - 📖 **Wikipedia**: Factual summary and concept lookup
  - 🕐 **Clock/Date**: Live date, time, and timezone
  - 📝 **Notes Manager**: Persistent note saving, reading, and deletion
- **🔍 Tool Observability**: Expandable interactive cards showing exact arguments passed to tools and raw outputs.
- **💬 Dual Interfaces**: Run via the rich browser Web App or the lightweight CLI terminal.

---

## 🚀 How to Launch the Web App

1. Open your terminal in the agent folder:
   ```cmd
   cd C:\Users\Nitin\Desktop\agent
   ```
2. Run the application:
   ```cmd
   python app.py
   ```
3. Your browser will automatically open:
   👉 **http://localhost:8000**

---

## 💻 How to Run the Terminal CLI (Optional)

If you prefer chatting directly in Command Prompt:
```cmd
python agent.py
```

---

## 📁 Project Architecture

```
agent/
├── app.py            ← FastAPI backend server & API orchestrator
├── static/
│   └── index.html    ← Modern Web App UI (Tailwind, Marked, Highlight.js)
├── agent.py          ← Core terminal agent loop with failover
├── tools.py          ← 6 Tool implementations + OpenAI schemas
├── config.py         ← Safe API key configuration loader
├── requirements.txt  ← Python dependencies
└── .env              ← Private API keys (Gemini + Groq)
```
