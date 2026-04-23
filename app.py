"""
Interactive Movie Recommender Chatbot
Run with: uvicorn app:app --reload --port 8000
"""

import json
import logging
import uuid

import pandas as pd
from fastapi import FastAPI, Cookie
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from llm import TOP_MOVIES, get_recommendation, _client, _clean_json, MODEL

app = FastAPI()
logger = logging.getLogger("uvicorn.error")

SESSIONS: dict[str, dict] = {}


def get_session(session_id: str) -> dict:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "history": [],
            "watched_titles": [],
            "watched_ids": [],
            "recommended_ids": [],
            "recommended_titles": [],
            "pending_preferences": None,  # set when waiting for watch history before recommending
        }
    return SESSIONS[session_id]


SYSTEM_PROMPT = """You are a movie recommendation assistant. Be concise and conversational.

Rules:
- Use the full conversation history — never forget what was already recommended.
- If the user gives enough info (genre/mood/tone), set action to "recommend".
- Always recommend exactly 1 movie per response.
- If user says "same genre", "similar", or "more like that", use the previously recommended movie as context in preferences_summary.
- If you need more info, set action to "ask".
- For general replies set action to "chat".

Respond ONLY with valid JSON:
{
  "action": "ask" | "recommend" | "chat",
  "message": "<short friendly reply>",
  "preferences_summary": "<what they want — required when action is recommend>"
}"""


def converse(session: dict, user_message: str) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    context_parts = []
    if session["watched_titles"]:
        context_parts.append(f"User has already watched: {', '.join(session['watched_titles'])}")
    if session["recommended_titles"]:
        context_parts.append(f"Already recommended this session: {', '.join(session['recommended_titles'])}")
    if context_parts:
        messages.append({"role": "system", "content": " | ".join(context_parts)})

    messages.extend(session["history"])
    messages.append({"role": "user", "content": user_message})

    client = _client()
    response = client.chat(model=MODEL, messages=messages, format="json")
    raw = response.message.content or ""
    return json.loads(_clean_json(raw))


def parse_onboarding_history(message: str, session: dict) -> list[str]:
    """Parse a free-form watch history message and store matched titles."""
    if message.strip().lower() in ("none", "no", "nothing", "n/a", "nope", "0", ""):
        return []
    import re
    parts = re.split(r"[,;\n]|\band\b", message, flags=re.IGNORECASE)
    found = []
    for part in parts:
        title = part.strip().strip("'\".,!-").strip()
        if not title:
            continue
        match = TOP_MOVIES[TOP_MOVIES["title"].str.lower() == title.lower()]
        if not match.empty:
            canonical = match.iloc[0]["title"]
            tid = int(match.iloc[0]["tmdb_id"])
            if canonical not in session["watched_titles"]:
                session["watched_titles"].append(canonical)
            if tid not in session["watched_ids"]:
                session["watched_ids"].append(tid)
            found.append(canonical)
        else:
            if title not in session["watched_titles"]:
                session["watched_titles"].append(title)
            found.append(title)
    return found


def parse_watched_from_message(message: str, session: dict):
    """Detect 'already seen X' pattern and update watched history."""
    lower = message.lower()
    triggers = ["i've already seen", "i have already seen", "already seen", "i've seen", "i watched", "seen it"]
    for trigger in triggers:
        if trigger in lower:
            # Extract title from the card button format: "I've already seen <Title>"
            idx = lower.find(trigger) + len(trigger)
            title = message[idx:].strip().strip("'\".,!").strip()
            if title and title not in session["watched_titles"]:
                session["watched_titles"].append(title)
                # Try to match tmdb_id from TOP_MOVIES
                match = TOP_MOVIES[TOP_MOVIES["title"].str.lower() == title.lower()]
                if not match.empty:
                    tid = int(match.iloc[0]["tmdb_id"])
                    if tid not in session["watched_ids"]:
                        session["watched_ids"].append(tid)
            break


class ChatRequest(BaseModel):
    message: str


@app.get("/", response_class=HTMLResponse)
async def index():
    import os
    with open(os.path.join(os.path.dirname(__file__), "templates", "index.html")) as f:
        return f.read()


@app.post("/chat")
async def chat(
    req: ChatRequest,
    session_id: str = Cookie(default=None),
):
    # Bug 1 fix: track whether we need to set cookie, build JSONResponse before returning
    new_session = not session_id or session_id not in SESSIONS
    if new_session:
        session_id = str(uuid.uuid4())

    session = get_session(session_id)

    # If we're waiting for watch history, parse it then generate the recommendation
    if session["pending_preferences"] is not None:
        found = parse_onboarding_history(req.message, session)
        preferences = session["pending_preferences"]
        session["pending_preferences"] = None

        excluded_ids = set(session["watched_ids"]) | set(session["recommended_ids"])
        try:
            rec = get_recommendation(preferences, session["watched_titles"], list(excluded_ids))
        except Exception as e:
            logger.error(f"Recommendation error after history: {e}")
            resp = JSONResponse({"type": "error", "message": str(e)})
            if new_session:
                resp.set_cookie("session_id", session_id, httponly=True)
            return resp

        tmdb_id = int(rec["tmdb_id"])
        description = rec["description"]
        row_matches = TOP_MOVIES[TOP_MOVIES["tmdb_id"] == tmdb_id]
        movie_data = {}
        if not row_matches.empty:
            row = row_matches.iloc[0]
            movie_data = {
                "title": row["title"],
                "year": int(row["year"]) if pd.notna(row.get("year")) else "",
                "genres": row.get("genres", ""),
                "rating": float(row["vote_average"]) if pd.notna(row.get("vote_average")) else 0,
                "director": row.get("director", ""),
                "cast": str(row.get("top_cast", ""))[:80],
                "poster": row.get("poster_path", ""),
                "tmdb_url": row.get("tmdb_url", ""),
            }
        session["recommended_ids"].append(tmdb_id)
        session["recommended_titles"].append(movie_data.get("title", str(tmdb_id)))

        intro = f"Got it — excluding {', '.join(found)}. Here's my pick:" if found else "Here's my pick:"
        resp = JSONResponse({
            "type": "recommendation",
            "message": intro,
            "recommendations": [{"tmdb_id": tmdb_id, "description": description, "movie": movie_data}],
        })
        if new_session:
            resp.set_cookie("session_id", session_id, httponly=True)
        return resp

    # Parse "already seen" buttons mid-conversation
    parse_watched_from_message(req.message, session)

    try:
        result = converse(session, req.message)
    except Exception as e:
        logger.error(f"LLM converse error: {e}")
        resp = JSONResponse({"type": "error", "message": f"LLM error: {e}"})
        if new_session:
            resp.set_cookie("session_id", session_id, httponly=True)
        return resp

    action = result.get("action", "chat")
    message = result.get("message", "")
    count = 1  # always recommend exactly 1 movie

    # Update conversation history
    session["history"].append({"role": "user", "content": req.message})
    session["history"].append({"role": "assistant", "content": message})
    if len(session["history"]) > 12:
        session["history"] = session["history"][-12:]

    if action == "recommend":
        # Store preferences and ask for watch history before generating
        session["pending_preferences"] = result.get("preferences_summary", req.message)
        resp = JSONResponse({
            "type": "message",
            "message": "Before I pick something — what movies have you already seen? I'll make sure not to recommend them. (Say 'none' to skip.)",
        })
        if new_session:
            resp.set_cookie("session_id", session_id, httponly=True)
        return resp

    resp = JSONResponse({"type": "message", "message": message})
    if new_session:
        resp.set_cookie("session_id", session_id, httponly=True)
    return resp


@app.post("/reset")
async def reset(session_id: str = Cookie(default=None)):
    if session_id and session_id in SESSIONS:
        SESSIONS[session_id] = {
            "history": [],
            "watched_titles": [],
            "watched_ids": [],
            "recommended_ids": [],
            "recommended_titles": [],
            "pending_preferences": None,
        }
    return JSONResponse({"status": "ok"})
