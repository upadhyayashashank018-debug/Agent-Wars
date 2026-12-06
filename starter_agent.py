"""Game-agnostic tournament bot shell for AgentWars.

Guaranteed safe turn execution:
- Wraps decision logic in `try ... except` with `random.choice(legal_moves)` fallback.
- Tracks elapsed turn time with `time.perf_counter()` and stops at 75% of the turn limit.
- Delegates search/navigation to `algorithms.py` via duck-typed game state hooks.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Callable, Sequence

from algorithms import (
    Coord,
    _evaluate_state,
    astar_shortest_path,
    bfs_flood_fill,
    minimax_alpha_beta,
    monte_carlo_rollout,
)


class StarterAgent:
    """Game-agnostic bot shell with strict timeout and exception guards."""

    def __init__(
        self,
        name: str = "StarterAgent",
        turn_limit_s: float = 0.05,
        max_depth: int = 2,
        mc_simulations: int = 16,
        seed: int | None = None,
    ) -> None:
        self.name = name
        self.default_turn_limit_s = float(turn_limit_s)
        self.max_depth = int(max_depth)
        self.mc_simulations = int(mc_simulations)
        self.rng = random.Random(seed)
        self.crash_count = 0
        self.timeout_fallbacks = 0

    def choose_move(self, state: Any, turn_limit_s: float | None = None) -> Any:
        """Select a legal move within 75% of the turn time limit.

        Never raises and never intentionally exceeds the turn budget; falls back
        to `random.choice(legal_moves)` on any error or empty search result.
        """
        start_time = time.perf_counter()
        legal_moves = self._extract_legal_moves(state)
        if not legal_moves:
            return None

        limit_s = self._resolve_turn_limit(state, turn_limit_s)
        # Hard cutoff at 75% of the allowed turn time.
        deadline = start_time + (0.75 * limit_s)

        try:
            if len(legal_moves) == 1:
                return legal_moves[0]

            if time.perf_counter() >= deadline:
                self.timeout_fallbacks += 1
                return self.rng.choice(legal_moves)

            chosen = self._search_best_move(state, legal_moves, deadline)
            if chosen in legal_moves:
                return chosen

            return self.rng.choice(legal_moves)
        except Exception:
            self.crash_count += 1
            return self.rng.choice(legal_moves)

    def _resolve_turn_limit(self, state: Any, explicit_limit_s: float | None) -> float:
        """Determine turn limit in seconds from argument, state, or default."""
        if explicit_limit_s is not None:
            return max(1e-4, float(explicit_limit_s))
        if isinstance(state, dict):
            if "turn_limit_s" in state:
                return max(1e-4, float(state["turn_limit_s"]))
            if "turn_limit_ms" in state:
                return max(1e-4, float(state["turn_limit_ms"]) / 1000.0)
        for attr in ("turn_limit_s", "time_limit", "turn_limit"):
            if hasattr(state, attr):
                val = getattr(state, attr)
                if val is not None:
                    return max(1e-4, float(val))
        if hasattr(state, "turn_limit_ms") and getattr(state, "turn_limit_ms") is not None:
            return max(1e-4, float(getattr(state, "turn_limit_ms")) / 1000.0)
        return self.default_turn_limit_s

    def _extract_legal_moves(self, state: Any) -> list[Any]:
        """Extract legal moves from a duck-typed state object or dictionary."""
        try:
            if isinstance(state, dict):
                return list(state.get("legal_moves", ()))
            if hasattr(state, "legal_moves"):
                attr = state.legal_moves
                return list(attr() if callable(attr) else attr)
            if hasattr(state, "get_legal_moves"):
                return list(state.get_legal_moves())
        except Exception:
            self.crash_count += 1
        return []

    def _search_best_move(
        self,
        state: Any,
        legal_moves: Sequence[Any],
        deadline: float,
    ) -> Any:
        """Select the strongest move before `deadline` using available state hooks.

        HOOK: Replace or extend scoring in `_evaluate_state` / `_spatial_bonus`
        once mystery game rules are revealed at kickoff.
        """
        can_simulate = hasattr(state, "apply_move") and (
            hasattr(state, "evaluate") or hasattr(state, "heuristic")
        )
        if not can_simulate:
            return self._score_dict_or_static(state, legal_moves, deadline)

        player_id = getattr(state, "current_player", 0)
        if callable(player_id):
            player_id = player_id()

        # 1. Fast 1-ply baseline + optional spatial A*/BFS evaluation.
        best_move = legal_moves[0]
        best_score = -math.inf
        move_scores: list[tuple[float, int, Any]] = []

        for idx, move in enumerate(legal_moves):
            if time.perf_counter() >= deadline:
                self.timeout_fallbacks += 1
                return best_move
            child = state.apply_move(move)
            score = self._evaluate_child(state, child, move, player_id, deadline)
            move_scores.append((score, idx, move))
            if score > best_score:
                best_score = score
                best_move = move

        # 2. Iterative-deepening alpha-beta search if time remains.
        if self.max_depth >= 2 and time.perf_counter() < deadline:
            spatial_by_idx = {idx: s for s, idx, _ in move_scores}
            ordered_moves = [
                (idx, m) for _, idx, m in sorted(move_scores, key=lambda x: x[0], reverse=True)
            ]
            for depth in range(2, self.max_depth + 1):
                if time.perf_counter() >= deadline:
                    break
                completed = True
                depth_best_score = -math.inf
                depth_best_move = best_move
                alpha = -math.inf
                for idx, move in ordered_moves:
                    if time.perf_counter() >= deadline:
                        completed = False
                        break
                    child = state.apply_move(move)
                    child_cur = getattr(child, "current_player", None)
                    if callable(child_cur):
                        child_cur = child_cur()
                    next_max = True if child_cur is None else (child_cur == player_id)
                    score, _ = minimax_alpha_beta(
                        child,
                        depth - 1,
                        player_id,
                        alpha=alpha,
                        beta=math.inf,
                        maximizing=next_max,
                        deadline=deadline,
                    )
                    # Blend deeper tactical score with root spatial navigation bonus.
                    combined = score + (0.25 * (spatial_by_idx[idx] - _evaluate_state(child, player_id)))
                    if combined > depth_best_score:
                        depth_best_score = combined
                        depth_best_move = move
                    if depth_best_score > alpha:
                        alpha = depth_best_score
                if completed:
                    best_move = depth_best_move
                    best_score = depth_best_score
                else:
                    break

        # 3. Optional Monte Carlo tie-breaker when top moves are near-identical.
        if self.mc_simulations > 0 and len(move_scores) > 1 and time.perf_counter() < deadline:
            top_score = max(s for s, _, _ in move_scores)
            tied = [m for s, _, m in move_scores if abs(s - top_score) < 1e-6]
            if len(tied) > 1:
                sims_each = max(1, min(self.mc_simulations, 8) // len(tied))
                mc_best = best_move
                mc_best_val = -math.inf
                for move in tied:
                    if time.perf_counter() >= deadline:
                        break
                    child = state.apply_move(move)
                    val = monte_carlo_rollout(
                        child,
                        simulations=sims_each,
                        player=player_id,
                        max_rollout_depth=12,
                        deadline=deadline,
                        eval_fn=self._eval_with_spatial,
                        rng=self.rng,
                    )
                    if val > mc_best_val:
                        mc_best_val = val
                        mc_best = move
                best_move = mc_best

        return best_move

    def _eval_with_spatial(self, state: Any, player_id: Any) -> float:
        """Combine state's built-in evaluation with generic spatial features."""
        base = _evaluate_state(state, player_id)
        return base + self._spatial_bonus(state, player_id, deadline=None)

    def _evaluate_child(
        self,
        parent: Any,
        child: Any,
        move: Any,
        player_id: Any,
        deadline: float,
    ) -> float:
        """Score an immediate successor state before `deadline`."""
        base = _evaluate_state(child, player_id)
        bonus = self._spatial_bonus(child, player_id, deadline=deadline)
        return base + bonus

    def _spatial_bonus(
        self,
        state: Any,
        player_id: Any,
        deadline: float | None,
    ) -> float:
        """Compute game-agnostic grid navigation bonus via A* and BFS flood fill.

        Activated only if `state` exposes `grid`, `agent_pos(player)`, and
        `target_positions()`.
        """
        if not (
            hasattr(state, "grid")
            and hasattr(state, "agent_pos")
            and hasattr(state, "target_positions")
        ):
            return 0.0

        grid = state.grid
        pos: Coord = state.agent_pos(player_id)
        targets: Sequence[Coord] = state.target_positions()

        bonus = 0.0
        if targets:
            # Check A* path length to the closest Manhattan targets (top 2 candidates).
            ranked = sorted(targets, key=lambda t: abs(t[0] - pos[0]) + abs(t[1] - pos[1]))[:2]
            best_dist = math.inf
            for goal in ranked:
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                path = astar_shortest_path(grid, pos, goal, deadline=deadline)
                if path:
                    dist = len(path) - 1
                    if dist < best_dist:
                        best_dist = dist
            if best_dist < math.inf:
                bonus += 4.0 / (1.0 + best_dist)

        if deadline is None or time.perf_counter() < deadline:
            reachable = bfs_flood_fill(grid, pos, deadline=deadline, max_cells=25)
            bonus += 0.02 * min(reachable, 25)

        return bonus

    def _score_dict_or_static(
        self,
        state: Any,
        legal_moves: Sequence[Any],
        deadline: float,
    ) -> Any:
        """Handle simple dict/callback states that do not implement `apply_move`."""
        if isinstance(state, dict) and callable(state.get("score_move")):
            scorer: Callable[[Any, Any], float] = state["score_move"]
            best_move = legal_moves[0]
            best_val = -math.inf
            for move in legal_moves:
                if time.perf_counter() >= deadline:
                    break
                val = float(scorer(state, move))
                if val > best_val:
                    best_val = val
                    best_move = move
            return best_move
        return self.rng.choice(legal_moves)


_DEFAULT_AGENT = StarterAgent()


def choose_move(state: Any, turn_limit_s: float | None = None) -> Any:
    """Module-level entrypoint compatible with standard bot runners."""
    return _DEFAULT_AGENT.choose_move(state, turn_limit_s=turn_limit_s)
