"""Game-agnostic search and graph algorithms for AgentWars.

Uses only the Python standard library and NumPy.
"""

from __future__ import annotations

from collections import deque
import heapq
import math
import random
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np

Coord = tuple[int, int]
GridLike = np.ndarray | Sequence[Sequence[Any]] | Sequence[str]

DEFAULT_BLOCKED = (1, -1, "#", "X", "W")


def _grid_dimensions(grid: GridLike) -> tuple[int, int]:
    """Return (rows, cols) for a 2D NumPy array or nested sequence."""
    if isinstance(grid, np.ndarray):
        if grid.ndim != 2:
            raise ValueError(f"Expected 2D grid, got shape {grid.shape}")
        return int(grid.shape[0]), int(grid.shape[1])
    rows = len(grid)
    if rows == 0:
        return 0, 0
    cols = len(grid[0])
    return rows, cols


def _is_open(
    grid: GridLike,
    pos: Coord,
    rows: int,
    cols: int,
    blocked: tuple[Any, ...] = DEFAULT_BLOCKED,
) -> bool:
    """Return True if pos is inside bounds and not a blocked cell."""
    r, c = pos
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return False
    cell = grid[r, c] if isinstance(grid, np.ndarray) else grid[r][c]
    if isinstance(cell, (bool, np.bool_)):
        return not bool(cell)
    return cell not in blocked


def bfs_flood_fill(
    grid: GridLike,
    start: Coord,
    blocked: tuple[Any, ...] = DEFAULT_BLOCKED,
    deadline: float | None = None,
    max_cells: int | None = None,
) -> int:
    """Count reachable open cells from start using 4-directional BFS.

    Args:
        grid: 2D NumPy array, list of lists, or list of strings.
        start: Starting (row, col) coordinate.
        blocked: Cell values considered impassable (booleans True are also blocked).
        deadline: Optional time.perf_counter() timestamp to stop early.
        max_cells: Optional cap to stop once at least this many cells are reached.

    Returns:
        Number of reachable open cells including start (0 if start is invalid/blocked).
    """
    rows, cols = _grid_dimensions(grid)
    sr, sc = int(start[0]), int(start[1])
    if not _is_open(grid, (sr, sc), rows, cols, blocked):
        return 0

    blocked_set = set(blocked)
    is_np = isinstance(grid, np.ndarray)
    visited = {(sr, sc)}
    queue: deque[Coord] = deque([(sr, sc)])
    count = 1
    neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))

    while queue:
        if max_cells is not None and count >= max_cells:
            break
        if deadline is not None and (count & 63) == 0 and time.perf_counter() >= deadline:
            break
        r, c = queue.popleft()
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                nxt = (nr, nc)
                if nxt in visited:
                    continue
                cell = grid[nr, nc] if is_np else grid[nr][nc]
                if isinstance(cell, (bool, np.bool_)):
                    if cell:
                        continue
                elif cell in blocked_set:
                    continue
                visited.add(nxt)
                queue.append(nxt)
                count += 1

    return count


def astar_shortest_path(
    grid: GridLike,
    start: Coord,
    goal: Coord,
    blocked: tuple[Any, ...] = DEFAULT_BLOCKED,
    deadline: float | None = None,
) -> list[Coord]:
    """Find a shortest 4-directional path from start to goal using A*.

    Args:
        grid: 2D NumPy array, list of lists, or list of strings.
        start: Starting (row, col) coordinate.
        goal: Target (row, col) coordinate.
        blocked: Cell values considered impassable.
        deadline: Optional time.perf_counter() timestamp to abort search.

    Returns:
        List of (row, col) coordinates from start to goal inclusive, or [] if unreachable.
    """
    rows, cols = _grid_dimensions(grid)
    sr, sc = int(start[0]), int(start[1])
    gr, gc = int(goal[0]), int(goal[1])
    start_pos = (sr, sc)
    goal_pos = (gr, gc)

    if not _is_open(grid, start_pos, rows, cols, blocked):
        return []
    if not _is_open(grid, goal_pos, rows, cols, blocked):
        return []
    if start_pos == goal_pos:
        return [start_pos]

    blocked_set = set(blocked)
    is_np = isinstance(grid, np.ndarray)
    open_heap: list[tuple[int, int, Coord]] = []
    counter = 0
    h0 = abs(sr - gr) + abs(sc - gc)
    heapq.heappush(open_heap, (h0, counter, start_pos))

    g_score: dict[Coord, int] = {start_pos: 0}
    came_from: dict[Coord, Coord] = {}
    closed: set[Coord] = set()
    neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
    expansions = 0

    while open_heap:
        if deadline is not None and (expansions & 63) == 0 and time.perf_counter() >= deadline:
            return []

        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_pos:
            path: list[Coord] = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        closed.add(current)
        expansions += 1
        cur_g = g_score[current]
        r, c = current

        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            nxt = (nr, nc)
            if nxt in closed:
                continue
            cell = grid[nr, nc] if is_np else grid[nr][nc]
            if isinstance(cell, (bool, np.bool_)):
                if cell:
                    continue
            elif cell in blocked_set:
                continue

            tentative_g = cur_g + 1
            if tentative_g < g_score.get(nxt, 1_000_000_000):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f_score = tentative_g + abs(nr - gr) + abs(nc - gc)
                counter += 1
                heapq.heappush(open_heap, (f_score, counter, nxt))

    return []


def _get_legal_moves(state: Any) -> list[Any]:
    """Extract legal moves from a duck-typed game state."""
    if hasattr(state, "legal_moves"):
        attr = state.legal_moves
        return list(attr() if callable(attr) else attr)
    if hasattr(state, "get_legal_moves"):
        return list(state.get_legal_moves())
    if isinstance(state, dict) and "legal_moves" in state:
        return list(state["legal_moves"])
    raise AttributeError("State must define legal_moves() or get_legal_moves()")


def _apply_move(state: Any, move: Any) -> Any:
    """Apply a move to a duck-typed game state."""
    if hasattr(state, "apply_move"):
        return state.apply_move(move)
    if hasattr(state, "next_state"):
        return state.next_state(move)
    raise AttributeError("State must define apply_move(move) or next_state(move)")


def _is_terminal(state: Any) -> bool:
    """Check whether a duck-typed game state is terminal."""
    if hasattr(state, "is_terminal"):
        attr = state.is_terminal
        return bool(attr() if callable(attr) else attr)
    if hasattr(state, "is_game_over"):
        attr = state.is_game_over
        return bool(attr() if callable(attr) else attr)
    return False


def _evaluate_state(state: Any, player: Any) -> float:
    """Evaluate a duck-typed game state from `player`'s perspective."""
    if hasattr(state, "evaluate"):
        try:
            return float(state.evaluate(player))
        except TypeError:
            return float(state.evaluate())
    if hasattr(state, "heuristic"):
        try:
            return float(state.heuristic(player))
        except TypeError:
            return float(state.heuristic())
    raise AttributeError("State must define evaluate(player) or heuristic(player)")


def _current_player(state: Any) -> Any | None:
    """Return active player identifier if exposed on state."""
    if hasattr(state, "current_player"):
        attr = state.current_player
        return attr() if callable(attr) else attr
    return None


def minimax_alpha_beta(
    state: Any,
    depth: int,
    max_player: Any,
    alpha: float = -math.inf,
    beta: float = math.inf,
    maximizing: bool | None = None,
    deadline: float | None = None,
    eval_fn: Callable[[Any, Any], float] | None = None,
) -> tuple[float, Any | None]:
    """Run depth-limited Minimax search with Alpha-Beta pruning.

    Supports any duck-typed `state` exposing:
      - `legal_moves()` / `get_legal_moves()`
      - `apply_move(move)` / `next_state(move)`
      - `is_terminal()` (optional)
      - `evaluate(player)` (or custom `eval_fn`)
      - `current_player` (optional; used to infer maximizing vs minimizing nodes)

    Args:
        state: Current game state.
        depth: Remaining search plies (>= 0).
        max_player: Player ID from whose perspective the score is evaluated.
        alpha: Lower bound for alpha-beta pruning.
        beta: Upper bound for alpha-beta pruning.
        maximizing: Explicit turn polarity; inferred from `state.current_player == max_player`
            when omitted.
        deadline: Optional time.perf_counter() timestamp to stop search early.
        eval_fn: Optional custom evaluation callback `eval_fn(state, max_player)`.

    Returns:
        Tuple `(best_score, best_move)`.
    """
    evaluator = eval_fn if eval_fn is not None else _evaluate_state

    if deadline is not None and time.perf_counter() >= deadline:
        return evaluator(state, max_player), None

    if depth <= 0 or _is_terminal(state):
        return evaluator(state, max_player), None

    moves = _get_legal_moves(state)
    if not moves:
        return evaluator(state, max_player), None

    if maximizing is None:
        cur = _current_player(state)
        is_max = True if cur is None else (cur == max_player)
    else:
        is_max = maximizing

    best_move = moves[0]

    if is_max:
        best_score = -math.inf
        evaluated_any = False
        for move in moves:
            if deadline is not None and time.perf_counter() >= deadline:
                if not evaluated_any:
                    return evaluator(state, max_player), best_move
                break
            child = _apply_move(state, move)
            child_cur = _current_player(child)
            next_max = (child_cur == max_player) if child_cur is not None else (not is_max)
            score, _ = minimax_alpha_beta(
                child,
                depth - 1,
                max_player,
                alpha=alpha,
                beta=beta,
                maximizing=next_max,
                deadline=deadline,
                eval_fn=evaluator,
            )
            evaluated_any = True
            if score > best_score:
                best_score = score
                best_move = move
            if best_score > alpha:
                alpha = best_score
            if beta <= alpha:
                break
        return best_score, best_move

    best_score = math.inf
    evaluated_any = False
    for move in moves:
        if deadline is not None and time.perf_counter() >= deadline:
            if not evaluated_any:
                return evaluator(state, max_player), best_move
            break
        child = _apply_move(state, move)
        child_cur = _current_player(child)
        next_max = (child_cur == max_player) if child_cur is not None else (not is_max)
        score, _ = minimax_alpha_beta(
            child,
            depth - 1,
            max_player,
            alpha=alpha,
            beta=beta,
            maximizing=next_max,
            deadline=deadline,
            eval_fn=evaluator,
        )
        evaluated_any = True
        if score < best_score:
            best_score = score
            best_move = move
        if best_score < beta:
            beta = best_score
        if beta <= alpha:
            break
    return best_score, best_move


def monte_carlo_rollout(
    state: Any,
    simulations: int = 100,
    player: Any | None = None,
    max_rollout_depth: int = 40,
    deadline: float | None = None,
    eval_fn: Callable[[Any, Any], float] | None = None,
    rng: random.Random | None = None,
) -> float:
    """Estimate state value via random Monte Carlo playout simulations.

    Args:
        state: Starting game state for rollouts.
        simulations: Number of random playouts to run.
        player: Player ID to score from (defaults to `state.current_player`).
        max_rollout_depth: Maximum plies per random playout.
        deadline: Optional time.perf_counter() timestamp to stop early.
        eval_fn: Optional custom evaluation callback `eval_fn(state, player)`.
        rng: Optional `random.Random` instance for reproducibility.

    Returns:
        Average evaluation score across completed simulations.
    """
    if simulations <= 0:
        raise ValueError("simulations must be positive")

    evaluator = eval_fn if eval_fn is not None else _evaluate_state
    target_player = _current_player(state) if player is None else player
    rand = rng if rng is not None else random

    if _is_terminal(state):
        return evaluator(state, target_player)

    total_score = 0.0
    completed = 0

    for _ in range(simulations):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        sim_state = state
        for _ in range(max_rollout_depth):
            if _is_terminal(sim_state):
                break
            moves = _get_legal_moves(sim_state)
            if not moves:
                break
            sim_state = _apply_move(sim_state, rand.choice(moves))
        total_score += evaluator(sim_state, target_player)
        completed += 1

    if completed == 0:
        return evaluator(state, target_player)
    return total_score / completed


def monte_carlo_best_move(
    state: Any,
    simulations: int = 100,
    player: Any | None = None,
    max_rollout_depth: int = 40,
    deadline: float | None = None,
    eval_fn: Callable[[Any, Any], float] | None = None,
    rng: random.Random | None = None,
) -> tuple[Any | None, float]:
    """Select the move with the highest Monte Carlo rollout score."""
    moves = _get_legal_moves(state)
    if not moves:
        return None, -math.inf

    target_player = _current_player(state) if player is None else player
    sims_per_move = max(1, simulations // len(moves))
    best_move = moves[0]
    best_score = -math.inf

    for move in moves:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        child = _apply_move(state, move)
        score = monte_carlo_rollout(
            child,
            simulations=sims_per_move,
            player=target_player,
            max_rollout_depth=max_rollout_depth,
            deadline=deadline,
            eval_fn=eval_fn,
            rng=rng,
        )
        if score > best_score:
            best_score = score
            best_move = move

    return best_move, best_score


def numpy_grid_stats(grid: GridLike) -> dict[str, int]:
    """Return quick summary counts for a 2D NumPy grid."""
    arr = np.asarray(grid)
    return {
        "rows": int(arr.shape[0]) if arr.ndim >= 1 else 0,
        "cols": int(arr.shape[1]) if arr.ndim >= 2 else 0,
        "total_cells": int(arr.size),
    }
