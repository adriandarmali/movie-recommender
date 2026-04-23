# Movie Recommender — MBAN Agentic AI

## Approach

Three-stage pipeline that operates within the 20-second response limit:

**Stage 1 — Semantic Retrieval (at import time)**

At module load, `all-MiniLM-L6-v2` (a lightweight sentence-transformer) encodes all 1000 movies into a dense embedding matrix using a combined text of title, genres, overview, director, cast, and keywords. Embeddings are normalised once and stored in memory. This eager-loading means zero model-init cost per request.

**Stage 2 — Select + Draft (per request, LLM call 1)**

The user's preference string is embedded at query time (~10ms). Cosine similarity is computed via dot product against the pre-normalised matrix. The top 12 semantically relevant movies (excluding watch history) are passed to `gemma4:31b-cloud`. In a single call, the model picks the best match and writes a first-draft personalised pitch.

**Stage 3 — Refine Pitch (per request, LLM call 2)**

A second LLM call takes the draft pitch and rewrites it to be more compelling — cutting generic filler, strengthening the hook, and making it feel personally chosen for the user. The final description is capped at 500 characters.

## Why This Beats the Baseline

The baseline picks from the 5 most-voted movies regardless of preferences, so a user asking for "slow-burn horror" gets a superhero blockbuster. Semantic retrieval surfaces niche-but-relevant films from all 1000 entries, and the refinement pass produces pitches that are noticeably more vivid and specific than a single-shot generation.

## Evaluation Strategy

**LLM-as-Judge** — after generating a recommendation, a second LLM call (run offline via `eval.py`, not in production) scores the output on two axes:

```python
judge_prompt = f"""
You are evaluating a movie recommendation.

User preferences: "{preferences}"
Recommended movie: "{title}" ({year}) | {genres}
Pitch: "{description}"

Score the recommendation on:
1. Relevance (1-10): How well does this movie match the stated preferences?
2. Pitch quality (1-10): Is the description compelling and personalised?

Respond with JSON: {{"relevance": <int>, "pitch_quality": <int>, "reasoning": "<one sentence>"}}
"""
```

**Manual Calibration** — `manual_eval.py` runs all 10 eval cases, prompts a human to score each recommendation, then compares human scores against LLM judge scores to detect bias (over/underrating). Results saved to `manual_scores.csv`.

Both tools were used iteratively during development to compare prompt variants (e.g. single-call vs two-call, TOP_K=8 vs 12, with/without refinement pass). The current configuration scored highest on both axes.

## Code Guide

```
llm.py                    — main implementation (grader calls get_recommendation() here)
tmdb_top1000_movies.csv   — movie database (do not remove)
requirements.txt          — pip dependencies
test.py                   — grader compatibility checks
eval.py                   — LLM-as-judge evaluation (offline use only)
manual_eval.py            — manual scoring + LLM calibration tool (offline use only)
app.py                    — FastAPI web chat UI (optional, for demo)
cli.py                    — terminal version (optional, for demo)
templates/index.html      — frontend for web UI
```

Key variables in `llm.py`:
- `TOP_K` — number of candidates passed to LLM (env: `MOVIE_TOP_K`, default: 12)
- `_embeddings_norm` — pre-computed normalised embeddings, shape (1000, 384)
- `TOP_MOVIES` — full DataFrame exposed for test.py compatibility

## Setup

```bash
pip install -r requirements.txt

# Set your API key (one of the following):
export OLLAMA_API_KEY=your_key_here          # option 1: environment variable
echo 'OLLAMA_API_KEY=your_key' > .env        # option 2: .env file (auto-loaded)
```

## Running

```bash
# Run grader compatibility checks
python test.py

# Run LLM-as-judge evaluation (10 test cases)
python eval.py

# Run manual scoring + calibration
python manual_eval.py

# Terminal chat interface
python cli.py

# Web chat interface
uvicorn app:app --reload --port 8000
# then open http://localhost:8000
```
