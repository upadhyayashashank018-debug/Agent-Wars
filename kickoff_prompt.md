# AgentWars Kickoff Prompt

Copy and paste the prompt below once the mystery game rules, state schema, and turn limits are announced.

---

```text
We are at the AgentWars tournament kickoff. Inspect the workspace (`starter_agent.py`, `algorithms.py`, `practice_arena.py`, `agent.py`, and `requirements.txt`), then wire the official mystery game rules below into our bot and local simulator.

### 1. Official Mystery Game Rules
- **Game Name / Summary:** <PASTE GAME OVERVIEW>
- **Players & Turn Order:** <e.g., 2 or 4 players, alternating vs simultaneous moves, max turns>
- **State Schema / Input Format:** <PASTE EXACT `state` OBJECT OR JSON/DICT FIELDS>
- **Legal Moves / Action Format:** <PASTE EXACT MOVE TYPES, VALIDATION RULES, AND RETURN FORMAT>
- **Win Condition & Scoring:** <PASTE TERMINAL CONDITIONS AND TIE-BREAKERS>
- **Turn Time Limit & Runner Entrypoint:** <e.g., 100 ms per turn; runner calls `agent.choose_move(state)` or `starter_agent.choose_move(state)`>
- **Allowed Packages:** <PASTE ALLOWED LIBRARIES, e.g., Python stdlib + numpy>

### 2. Required Implementation Tasks
1. **Wire the Game State & Rules (`practice_arena.py`):**
   - Update `practice_arena.py` so the state class accurately models the official rules, transition logic (`apply_move`), `legal_moves()`, `is_terminal()`, and `evaluate(player)`.
   - Update `GreedyBot` (and add any rule-specific heuristic baseline) so we can benchmark `StarterAgent` across 200 matches.

2. **Tune Search & Heuristics (`algorithms.py` & `starter_agent.py`):**
   - Keep `algorithms.py` restricted to Python standard library + `numpy`.
   - Adapt `StarterAgent._extract_legal_moves`, `_resolve_turn_limit`, `_spatial_bonus`, and `_eval_with_spatial` in `starter_agent.py` to match the official `state` schema and exploit game-specific tactics (e.g., `bfs_flood_fill` for territory/mobility, `astar_shortest_path` for pathing/blocking, `minimax_alpha_beta` for deterministic lookahead, or `monte_carlo_rollout` for stochastic/multiplayer uncertainty).
   - **CRITICAL:** Keep `choose_move(state)` wrapped in `try...except` with the `time.perf_counter()` cutoff at 75% of the official turn limit and `random.choice(legal_moves)` fallback so the bot never crashes or times out.

3. **Submission Entrypoint (`agent.py`):**
   - Export the competition runner's expected entrypoint in `agent.py` (forwarding to `starter_agent.py` or containing the wired `choose_move(state)`), matching the exact signature required by the tournament harness.

4. **Verify Locally:**
   - Run `.\.venv\Scripts\python.exe practice_arena.py` for 200 matches.
   - Confirm:
     - `0` crashes and `0` illegal moves.
     - Average turn time and p99 turn time stay safely below 75% of the official turn limit.
     - Strong win rate against both `RandomBot` (>85%) and `GreedyBot`.
```
