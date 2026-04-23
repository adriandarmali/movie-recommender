"""
Required environment variables:
  OLLAMA_API_KEY — Ollama Cloud API key (injected by grader)

Optional:
  MOVIE_TOP_K    — number of semantic candidates to pass to LLM (default: 12)
"""

import argparse
import json
import os
import re
import time

from dotenv import load_dotenv

load_dotenv()  # no-op if .env not present (e.g. on grader's machine)

import numpy as np
import ollama
import pandas as pd
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "gemma4:31b-cloud"
TOP_K = int(os.getenv("MOVIE_TOP_K", "12"))

DATA_PATH = os.path.join(os.path.dirname(__file__), "tmdb_top1000_movies.csv")

# ---------------------------------------------------------------------------
# Eager-load at import time
# ---------------------------------------------------------------------------

_df = pd.read_csv(DATA_PATH).reset_index(drop=True)
TOP_MOVIES = _df


def _movie_doc(row: pd.Series) -> str:
    parts = [str(row.get("title", ""))]
    for field, prefix, limit in [
        ("genres", "", 0),
        ("overview", "", 400),
        ("director", "Director: ", 0),
        ("top_cast", "Cast: ", 120),
        ("keywords", "", 100),
    ]:
        val = row.get(field)
        if pd.notna(val):
            text = str(val)[:limit] if limit else str(val)
            parts.append(f"{prefix}{text}")
    return " | ".join(parts)


print("Loading sentence-transformer and pre-computing embeddings...")
_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_docs = [_movie_doc(row) for _, row in _df.iterrows()]
_embeddings = _embedder.encode(_docs, convert_to_numpy=True, show_progress_bar=False, batch_size=64)
_norms = np.linalg.norm(_embeddings, axis=1, keepdims=True).clip(min=1e-9)
_embeddings_norm = _embeddings / _norms
print(f"Ready — {len(_df)} movies indexed.")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def _retrieve(preferences: str, history_id_set: set, k: int = TOP_K) -> pd.DataFrame:
    pref_emb = _embedder.encode([preferences], convert_to_numpy=True)[0]
    pref_emb = pref_emb / (np.linalg.norm(pref_emb) + 1e-9)
    scores = _embeddings_norm @ pref_emb
    ranked = np.argsort(scores)[::-1]
    results = []
    for idx in ranked:
        row = _df.iloc[idx]
        if int(row["tmdb_id"]) not in history_id_set:
            results.append(row)
        if len(results) >= k:
            break
    return pd.DataFrame(results)


def _format_candidates(candidates: pd.DataFrame) -> str:
    lines = []
    for row in candidates.itertuples():
        overview = str(row.overview)[:120] if pd.notna(row.overview) else ""
        cast = str(row.top_cast)[:60] if pd.notna(row.top_cast) else ""
        director = str(row.director) if pd.notna(row.director) else ""
        lines.append(
            f"tmdb_id={row.tmdb_id} | \"{row.title}\" ({row.year}) | {row.genres} | "
            f"{row.vote_average:.1f}/10 | Dir: {director} | Cast: {cast} | {overview}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def _client() -> ollama.Client:
    return ollama.Client(
        host="https://ollama.com",
        headers={"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"},
    )


def _clean_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _chat_json(prompt: str, retries: int = 2) -> dict:
    client = _client()
    last_err = None
    for attempt in range(retries + 1):
        try:
            response = client.chat(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                format="json",
            )
            raw = response.message.content
            if not raw or not raw.strip():
                raise ValueError("Empty response from LLM")
            return json.loads(_clean_json(raw))
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(1)
    raise last_err


# ---------------------------------------------------------------------------
# Two-stage pipeline: (1) select + draft pitch, (2) refine pitch
# ---------------------------------------------------------------------------


def _stage1_select_and_draft(preferences: str, history_text: str, candidate_block: str, candidate_ids: set) -> dict:
    prompt = f"""You are an expert film curator and pitch writer.

USER PREFERENCES: "{preferences}"
ALREADY WATCHED (do NOT pick): {history_text}

CANDIDATES (pick a tmdb_id from this list ONLY):
{candidate_block}

Step 1 — Pick the single best movie. Consider genre, tone, themes, and emotional register.
Step 2 — Write a first-draft pitch under 490 characters that:
  - Opens by directly echoing the user's own words
  - Names what makes THIS movie uniquely right for them
  - Is vivid and specific — no generic filler phrases
  - Does NOT spoil twists or endings
  - Only names actors listed in the cast above

Return ONLY valid JSON:
{{"tmdb_id": <integer from list above>, "title": "<title>", "description": "<draft pitch>"}}"""

    result = _chat_json(prompt)

    tmdb_id = int(result.get("tmdb_id", -1))
    if tmdb_id not in candidate_ids:
        fallback_id = next(iter(candidate_ids))
        result["tmdb_id"] = fallback_id
        row = _df[_df["tmdb_id"] == fallback_id]
        result["title"] = row.iloc[0]["title"] if not row.empty else ""
        result["description"] = "A great match for your preferences."

    return result


def _stage2_refine_pitch(preferences: str, title: str, draft: str) -> str:
    prompt = f"""You are a film critic who writes irresistible movie pitches.

The user wants: "{preferences}"
Movie: "{title}"
Current draft pitch: "{draft}"

Rewrite it to be more compelling. Rules:
- Must be under 490 characters
- Start with something that hooks the reader immediately
- Be more specific and vivid than the draft — cut any vague words
- Make the user feel this movie was chosen just for them
- No spoilers, no invented cast names

Return ONLY valid JSON:
{{"description": "<improved pitch>"}}"""

    result = _chat_json(prompt)
    return result.get("description", draft)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def get_recommendation(
    preferences: str,
    history: list[str],
    history_ids: list[int] | None = None,   # Bug 7 fix: no mutable default
) -> dict:
    """Return a dict with keys 'tmdb_id' (int) and 'description' (str <= 500 chars)."""
    history_id_set = set(history_ids or [])
    candidates = _retrieve(preferences, history_id_set)
    candidate_ids = set(candidates["tmdb_id"].astype(int))

    history_text = ", ".join(f'"{t}"' for t in history) if history else "none"
    candidate_block = _format_candidates(candidates)

    result = _stage1_select_and_draft(preferences, history_text, candidate_block, candidate_ids)
    tmdb_id = int(result["tmdb_id"])
    draft = result.get("description", "")
    title = result.get("title", "")

    description = _stage2_refine_pitch(preferences, title, draft)

    if len(description) > 500:
        description = description[:497] + "..."

    return {"tmdb_id": tmdb_id, "description": description}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preferences", type=str)
    parser.add_argument("--history", type=str)
    args = parser.parse_args()

    preferences = (
        args.preferences.strip() if args.preferences and args.preferences.strip()
        else input("Preferences: ").strip()
    )
    history_raw = (
        args.history.strip() if args.history and args.history.strip()
        else input("Watch history (optional, comma-separated): ").strip()
    )
    history = [t.strip() for t in history_raw.split(",") if t.strip()] if history_raw else []

    print("\nThinking...\n")
    t0 = time.perf_counter()
    result = get_recommendation(preferences, history)
    elapsed = time.perf_counter() - t0

    print(json.dumps(result, indent=2))
    print(f"\nServed in {elapsed:.2f}s")
