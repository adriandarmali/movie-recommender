"""
Terminal movie recommender.

Usage:
    OLLAMA_API_KEY=your_key python cli.py
"""

import os
import re
import sys

from dotenv import load_dotenv
load_dotenv()

from llm import TOP_MOVIES, get_recommendation

if not os.environ.get("OLLAMA_API_KEY"):
    print("ERROR: OLLAMA_API_KEY is not set.")
    print("Run:  OLLAMA_API_KEY=your_key python cli.py")
    sys.exit(1)


def parse_history(text: str) -> tuple[list[str], list[int]]:
    if text.strip().lower() in ("none", "no", "nothing", "n/a", "nope", "0", ""):
        return [], []
    parts = re.split(r"[,;\n]|\band\b", text, flags=re.IGNORECASE)
    titles, ids = [], []
    for part in parts:
        title = part.strip().strip("'\".,!-").strip()
        if not title:
            continue
        match = TOP_MOVIES[TOP_MOVIES["title"].str.lower() == title.lower()]
        if not match.empty:
            canonical = match.iloc[0]["title"]
            tid = int(match.iloc[0]["tmdb_id"])
            titles.append(canonical)
            ids.append(tid)
        else:
            titles.append(title)
    return titles, ids


def show_recommendation(rec: dict, watched_titles: list[str]):
    tmdb_id = int(rec["tmdb_id"])
    description = rec["description"]
    row = TOP_MOVIES[TOP_MOVIES["tmdb_id"] == tmdb_id]
    if not row.empty:
        r = row.iloc[0]
        print(f"\n{'─'*60}")
        print(f"  {r['title']} ({int(r['year']) if str(r.get('year','')).isdigit() else r.get('year','')})")
        print(f"  {r.get('genres','')}")
        print(f"  ★ {r.get('vote_average','')}/10  |  Dir. {r.get('director','')}")
        print(f"{'─'*60}")
        print(f"  {description}")
        print(f"{'─'*60}\n")
    else:
        print(f"\n  tmdb_id={tmdb_id}\n  {description}\n")


def main():
    print("\n🎬  Reelwise — Terminal Mode")
    print("  Type your preferences, answer the watch history question,")
    print("  then get your recommendation. Type 'quit' to exit.\n")

    watched_titles: list[str] = []
    watched_ids: list[int] = []
    recommended_ids: list[int] = []

    while True:
        preferences = input("What are you in the mood for? ").strip()
        if preferences.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if not preferences:
            continue

        history_input = input("What movies have you already seen? (comma-separated, or 'none') ").strip()
        new_titles, new_ids = parse_history(history_input)

        for t in new_titles:
            if t not in watched_titles:
                watched_titles.append(t)
        for i in new_ids:
            if i not in watched_ids:
                watched_ids.append(i)

        excluded = list(set(watched_ids) | set(recommended_ids))

        print("\n  Finding your movie…")
        try:
            rec = get_recommendation(preferences, watched_titles, excluded)
        except Exception as e:
            print(f"  Error: {e}\n")
            continue

        show_recommendation(rec, watched_titles)
        recommended_ids.append(int(rec["tmdb_id"]))

        again = input("Want another recommendation? (yes/no) ").strip().lower()
        if again not in ("yes", "y"):
            print("Enjoy your movie!")
            break


if __name__ == "__main__":
    main()
