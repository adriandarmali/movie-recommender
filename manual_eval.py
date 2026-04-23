"""
Manual scoring + LLM-judge calibration script.

For each eval case it:
  1. Gets a recommendation from get_recommendation()
  2. Asks you to score relevance and pitch quality (1-10)
  3. Also runs the LLM judge on the same result
  4. Saves everything to manual_scores.csv

Usage:
    OLLAMA_API_KEY=your_key python manual_eval.py

To skip the LLM judge (score manually only):
    OLLAMA_API_KEY=your_key python manual_eval.py --no-judge

To resume a previous session (skip already-scored cases):
    OLLAMA_API_KEY=your_key python manual_eval.py --resume
"""

import argparse
import json
import os
import re
import sys
import time

import ollama
import pandas as pd

from llm import TOP_MOVIES, get_recommendation, _clean_json, MODEL

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "manual_scores.csv")

CASES = [
    {"label": "Psychological thriller",  "preferences": "slow-burn psychological thriller with an unreliable narrator and a twist ending",           "history": ["Gone Girl"],                                          "history_ids": [209112]},
    {"label": "Feel-good comedy",        "preferences": "something funny and light for a Friday night, no violence or heavy topics",                 "history": [],                                                     "history_ids": []},
    {"label": "Cerebral sci-fi",         "preferences": "cerebral sci-fi that makes you think, minimal action, big ideas about time or consciousness","history": ["Interstellar", "Arrival"],                            "history_ids": [157336, 329865]},
    {"label": "Devastating romance",     "preferences": "I want to cry. A devastating love story with beautiful cinematography",                     "history": [],                                                     "history_ids": []},
    {"label": "Heist film",              "preferences": "stylish heist movie with a clever twist, ensemble cast, slick dialogue",                    "history": ["Ocean's Eleven"],                                     "history_ids": [161]},
    {"label": "Family animated",         "preferences": "animated movie the whole family can enjoy, heartwarming but not boring for adults",          "history": ["Toy Story", "Frozen"],                                "history_ids": [862, 109445]},
    {"label": "True crime / thriller",   "preferences": "based on a true story, crime or thriller, tension throughout, morally complex characters",  "history": [],                                                     "history_ids": []},
    {"label": "Epic fantasy",            "preferences": "epic fantasy with incredible world-building, not too dark, heroic journey",                 "history": ["The Lord of the Rings: The Fellowship of the Ring"],  "history_ids": [120]},
    {"label": "Action comedy",           "preferences": "action comedy that doesn't take itself seriously, fun set pieces, charismatic leads",       "history": [],                                                     "history_ids": []},
    {"label": "Indie drama",             "preferences": "quiet indie drama about ordinary people, realistic dialogue, understated performances",     "history": [],                                                     "history_ids": []},
]


def llm_judge(preferences: str, tmdb_id: int, description: str) -> dict:
    row_matches = TOP_MOVIES[TOP_MOVIES["tmdb_id"] == tmdb_id]
    if row_matches.empty:
        return {"relevance": None, "pitch_quality": None, "reasoning": "tmdb_id not found"}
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


def prompt_score(field: str) -> int:
    while True:
        raw = input(f"  Your {field} score (1-10): ").strip()
        try:
            val = int(raw)
            if 1 <= val <= 10:
                return val
            print("  Please enter a number between 1 and 10.")
        except ValueError:
            print("  Invalid input — enter a whole number.")


def print_divider():
    print("\n" + "=" * 70)


def run(use_judge: bool, resume: bool):
    already_scored = set()
    rows = []

    if resume and os.path.exists(OUTPUT_FILE):
        existing = pd.read_csv(OUTPUT_FILE)
        already_scored = set(existing["label"].tolist())
        rows = existing.to_dict("records")
        print(f"Resuming — {len(already_scored)} case(s) already scored: {', '.join(already_scored)}")

    remaining = [c for c in CASES if c["label"] not in already_scored]
    if not remaining:
        print("All cases already scored. Delete manual_scores.csv to start fresh.")
        return

    print(f"\n{'='*70}")
    print(f"  MANUAL EVALUATION  —  {len(remaining)} case(s) to score")
    print(f"  Scoring: Relevance (does the movie fit?) + Pitch quality (is the blurb good?)")
    print(f"  Both on a 1–10 scale.  Type 's' to skip a case.")
    print(f"{'='*70}")

    for i, case in enumerate(remaining, 1):
        print_divider()
        print(f"[{i}/{len(remaining)}]  {case['label'].upper()}")
        print(f"  Preferences : {case['preferences']}")
        if case["history"]:
            print(f"  Already seen: {', '.join(case['history'])}")

        print("\n  Getting recommendation…")
        t0 = time.perf_counter()
        try:
            rec = get_recommendation(case["preferences"], case["history"], case["history_ids"])
            elapsed = time.perf_counter() - t0
        except Exception as e:
            print(f"  ERROR: {e}")
            rows.append({"label": case["label"], "movie": "ERROR", "tmdb_id": None,
                         "manual_relevance": None, "manual_pitch": None,
                         "llm_relevance": None, "llm_pitch": None, "llm_reasoning": str(e)})
            _save(rows)
            continue

        tmdb_id = int(rec["tmdb_id"])
        description = rec.get("description", "")

        row_match = TOP_MOVIES[TOP_MOVIES["tmdb_id"] == tmdb_id]
        if not row_match.empty:
            r = row_match.iloc[0]
            movie_line = f"{r['title']} ({r.get('year','')})  |  {r.get('genres','')}  |  ★ {r.get('vote_average','')}"
            director = r.get("director", "")
            cast = str(r.get("top_cast", ""))[:80]
        else:
            movie_line = f"tmdb_id={tmdb_id} (not found in dataset)"
            director = cast = ""

        print(f"\n  ┌─ RECOMMENDED ({elapsed:.1f}s) {'─'*40}")
        print(f"  │  Movie   : {movie_line}")
        if director:
            print(f"  │  Director: {director}")
        if cast:
            print(f"  │  Cast    : {cast}")
        print(f"  │  Pitch   : {description}")
        print(f"  └{'─'*52}")

        # Manual scores
        print()
        skip = input("  Press Enter to score, or 's' to skip: ").strip().lower()
        if skip == "s":
            print("  Skipped.")
            continue

        manual_rel   = prompt_score("relevance")
        manual_pitch = prompt_score("pitch quality")

        # LLM judge
        llm_rel = llm_pitch = llm_reasoning = None
        if use_judge:
            print("\n  Running LLM judge…")
            try:
                scores = llm_judge(case["preferences"], tmdb_id, description)
                llm_rel      = scores.get("relevance")
                llm_pitch    = scores.get("pitch_quality")
                llm_reasoning = scores.get("reasoning", "")
                print(f"  LLM judge  → relevance={llm_rel}  pitch={llm_pitch}")
                print(f"               reasoning: {llm_reasoning}")
            except Exception as e:
                print(f"  LLM judge error: {e}")
                llm_reasoning = str(e)

        rows.append({
            "label":            case["label"],
            "preferences":      case["preferences"],
            "movie":            movie_line,
            "tmdb_id":          tmdb_id,
            "description":      description,
            "manual_relevance": manual_rel,
            "manual_pitch":     manual_pitch,
            "llm_relevance":    llm_rel,
            "llm_pitch":        llm_pitch,
            "llm_reasoning":    llm_reasoning,
        })
        _save(rows)
        print(f"  Saved  (manual: rel={manual_rel} pitch={manual_pitch})")

    print_divider()
    _print_summary(rows)


def _save(rows: list[dict]):
    pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)


def _print_summary(rows: list[dict]):
    df = pd.DataFrame(rows)
    scored = df.dropna(subset=["manual_relevance", "manual_pitch"])

    if scored.empty:
        print("No completed scores to summarise.")
        return

    print(f"\n{'SUMMARY':^70}")
    print(f"{'─'*70}")
    header = f"{'Label':<28} {'Movie':<22} {'ManRel':>6} {'ManPitch':>8} {'LLMRel':>6} {'LLMPitch':>8} {'Δ Rel':>6} {'Δ Pitch':>7}"
    print(header)
    print("─" * 70)

    for _, row in scored.iterrows():
        m_rel   = row["manual_relevance"]
        m_pitch = row["manual_pitch"]
        l_rel   = row.get("llm_relevance")
        l_pitch = row.get("llm_pitch")

        d_rel   = f"{m_rel - l_rel:+.0f}"   if pd.notna(l_rel)   else "  —"
        d_pitch = f"{m_pitch - l_pitch:+.0f}" if pd.notna(l_pitch) else "  —"
        l_rel_s   = f"{l_rel:.0f}"   if pd.notna(l_rel)   else "—"
        l_pitch_s = f"{l_pitch:.0f}" if pd.notna(l_pitch) else "—"
        movie_short = str(row.get("movie", ""))[:21]

        print(f"{str(row['label']):<28} {movie_short:<22} {m_rel:>6} {m_pitch:>8} {l_rel_s:>6} {l_pitch_s:>8} {d_rel:>6} {d_pitch:>7}")

    print("─" * 70)
    avg_m_rel   = scored["manual_relevance"].mean()
    avg_m_pitch = scored["manual_pitch"].mean()

    llm_scored = scored.dropna(subset=["llm_relevance", "llm_pitch"])
    if not llm_scored.empty:
        avg_l_rel   = llm_scored["llm_relevance"].mean()
        avg_l_pitch = llm_scored["llm_pitch"].mean()
        print(f"{'AVERAGE':<28} {'':<22} {avg_m_rel:>6.1f} {avg_m_pitch:>8.1f} {avg_l_rel:>6.1f} {avg_l_pitch:>8.1f} {avg_m_rel-avg_l_rel:>+6.1f} {avg_m_pitch-avg_l_pitch:>+7.1f}")

        print(f"\n  Manual avg  : relevance={avg_m_rel:.1f}  pitch={avg_m_pitch:.1f}")
        print(f"  LLM avg     : relevance={avg_l_rel:.1f}  pitch={avg_l_pitch:.1f}")

        bias_rel   = avg_m_rel - avg_l_rel
        bias_pitch = avg_m_pitch - avg_l_pitch
        print(f"\n  Calibration gap (manual − LLM):")
        print(f"    Relevance  : {bias_rel:+.1f}  {'(LLM overrates)' if bias_rel < -0.5 else '(LLM underrates)' if bias_rel > 0.5 else '(well-calibrated)'}")
        print(f"    Pitch      : {bias_pitch:+.1f}  {'(LLM overrates)' if bias_pitch < -0.5 else '(LLM underrates)' if bias_pitch > 0.5 else '(well-calibrated)'}")
    else:
        print(f"{'AVERAGE':<28} {'':<22} {avg_m_rel:>6.1f} {avg_m_pitch:>8.1f}")

    print(f"\n  Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judge, manual scores only")
    parser.add_argument("--resume",   action="store_true", help="Skip cases already in manual_scores.csv")
    args = parser.parse_args()

    if not os.environ.get("OLLAMA_API_KEY"):
        print("ERROR: OLLAMA_API_KEY is not set.")
        print("Run:  OLLAMA_API_KEY=your_key python manual_eval.py")
        sys.exit(1)

    run(use_judge=not args.no_judge, resume=args.resume)
