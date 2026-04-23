"""
LLM-as-Judge evaluation script.

Usage:
    python eval.py
"""

import json
import os
import re
import time

import ollama
import pandas as pd

from llm import TOP_MOVIES, get_recommendation

MODEL = "gemma4:31b-cloud"

CASES = [
    {"label": "Psychological thriller", "preferences": "slow-burn psychological thriller with an unreliable narrator and a twist ending", "history": ["Gone Girl"], "history_ids": [209112]},
    {"label": "Feel-good comedy", "preferences": "something funny and light for a Friday night, no violence or heavy topics", "history": [], "history_ids": []},
    {"label": "Cerebral sci-fi", "preferences": "cerebral sci-fi that makes you think, minimal action, big ideas about time or consciousness", "history": ["Interstellar", "Arrival"], "history_ids": [157336, 329865]},
    {"label": "Devastating romance", "preferences": "I want to cry. A devastating love story with beautiful cinematography", "history": [], "history_ids": []},
    {"label": "Heist film", "preferences": "stylish heist movie with a clever twist, ensemble cast, slick dialogue", "history": ["Ocean's Eleven"], "history_ids": [161]},
    {"label": "Family animated", "preferences": "animated movie the whole family can enjoy, heartwarming but not boring for adults", "history": ["Toy Story", "Frozen"], "history_ids": [862, 109445]},
    {"label": "True crime / thriller", "preferences": "based on a true story, crime or thriller, tension throughout, morally complex characters", "history": [], "history_ids": []},
    {"label": "Epic fantasy", "preferences": "epic fantasy with incredible world-building, not too dark, heroic journey", "history": ["The Lord of the Rings: The Fellowship of the Ring"], "history_ids": [120]},
    {"label": "Action comedy", "preferences": "action comedy that doesn't take itself seriously, fun set pieces, charismatic leads", "history": [], "history_ids": []},
    {"label": "Indie drama", "preferences": "quiet indie drama about ordinary people, realistic dialogue, understated performances", "history": [], "history_ids": []},
]

VALID_IDS = set(TOP_MOVIES["tmdb_id"].astype(int))


def _clean_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def judge(preferences: str, tmdb_id: int, description: str) -> dict:
    row_matches = TOP_MOVIES[TOP_MOVIES["tmdb_id"] == tmdb_id]
    if row_matches.empty:
        return {"relevance": 0, "pitch_quality": 0, "reasoning": "tmdb_id not found"}
    row = row_matches.iloc[0]
    title = f"{row['title']} ({row.get('year', '')})"
    genres = row.get("genres", "")

    prompt = f"""You are evaluating a movie recommendation.

User preferences: "{preferences}"
Recommended: "{title}" | {genres}
Pitch: "{description}"

Score:
1. Relevance (1-10): does this movie genuinely match the preferences?
2. Pitch quality (1-10): is the description compelling and personalised?

Return ONLY a JSON object:
{{"relevance": <int>, "pitch_quality": <int>, "reasoning": "<one sentence>"}}"""

    client = ollama.Client(
        host="https://ollama.com",
        headers={"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"},
    )
    response = client.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], format="json")
    raw = response.message.content or ""
    return json.loads(_clean_json(raw))


def run():
    if not os.environ.get("OLLAMA_API_KEY"):
        print("ERROR: OLLAMA_API_KEY not set.")
        return

    results = []
    print(f"\nRunning {len(CASES)} eval cases...\n")
    print(f"{'#':<3} {'Label':<25} {'Movie':<35} {'Rel':>4} {'Pitch':>6} {'Time':>6}  Reasoning")
    print("-" * 110)

    for i, case in enumerate(CASES, 1):
        t0 = time.perf_counter()
        try:
            rec = get_recommendation(case["preferences"], case["history"], case["history_ids"])
            elapsed = time.perf_counter() - t0

            tmdb_id = int(rec["tmdb_id"])
            description = str(rec.get("description", ""))

            if tmdb_id not in VALID_IDS:
                print(f"{i:<3} {case['label']:<25} {'FAIL: invalid tmdb_id':<35} {'':>4} {'':>6} {elapsed:>5.1f}s")
                results.append({"label": case["label"], "relevance": 0, "pitch_quality": 0, "elapsed": elapsed})
                continue
            if tmdb_id in set(case["history_ids"]):
                print(f"{i:<3} {case['label']:<25} {'FAIL: history movie recommended':<35} {'':>4} {'':>6} {elapsed:>5.1f}s")
                results.append({"label": case["label"], "relevance": 0, "pitch_quality": 0, "elapsed": elapsed})
                continue

            row = TOP_MOVIES[TOP_MOVIES["tmdb_id"] == tmdb_id].iloc[0]
            title = f"{row['title']} ({row.get('year', '')})"[:34]
            scores = judge(case["preferences"], tmdb_id, description)
            rel = scores.get("relevance", 0)
            pitch = scores.get("pitch_quality", 0)
            reasoning = scores.get("reasoning", "")[:60]

            print(f"{i:<3} {case['label']:<25} {title:<35} {rel:>4} {pitch:>6} {elapsed:>5.1f}s  {reasoning}")
            results.append({"label": case["label"], "relevance": rel, "pitch_quality": pitch, "elapsed": elapsed})

        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"{i:<3} {case['label']:<25} ERROR: {e}")
            results.append({"label": case["label"], "relevance": 0, "pitch_quality": 0, "elapsed": elapsed})

    valid = [r for r in results if r["relevance"] > 0]
    if valid:
        avg_rel = sum(r["relevance"] for r in valid) / len(valid)
        avg_pitch = sum(r["pitch_quality"] for r in valid) / len(valid)
        avg_time = sum(r["elapsed"] for r in results) / len(results)
        print("-" * 110)
        print(f"{'AVERAGE':<29} {'':<35} {avg_rel:>4.1f} {avg_pitch:>6.1f} {avg_time:>5.1f}s")
        print(f"\nTotal: {len(CASES)} | Scored: {len(valid)} | Avg relevance: {avg_rel:.1f}/10 | Avg pitch: {avg_pitch:.1f}/10")


if __name__ == "__main__":
    run()
