"""CodinGame Tron Battle bot: bfs_flood_fill + iterative-deepening Voronoi alpha-beta.

Paste this entire file directly into the CodinGame Tron Battle Python 3 editor.
"""

from __future__ import annotations

from collections import deque
import time
from typing import Any, Sequence

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

Coord = tuple[int, int]
GridLike = Sequence[Sequence[Any]] | Sequence[str]

DEFAULT_BLOCKED = (1, -1, "#", "X", "W")

WIDTH = 30
HEIGHT = 20
PLAYER_BLOCKED = (1, 2, 3, 4)
DIRECTIONS: tuple[tuple[str, int, int], ...] = (
    ("UP", 0, -1),
    ("DOWN", 0, 1),
    ("LEFT", -1, 0),
    ("RIGHT", 1, 0),
)
TURN_BUDGET_S = 0.065  # Strict 65 ms budget within CodinGame's 100 ms turn limit


class _SearchTimeout(Exception):
    """Raised internally when the turn deadline is reached during lookahead."""


def _grid_dimensions(grid: GridLike) -> tuple[int, int]:
    """Return (rows, cols) for a 2D NumPy array or nested sequence."""
    if np is not None and isinstance(grid, np.ndarray):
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
    is_np = np is not None and isinstance(grid, np.ndarray)
    cell = grid[r, c] if is_np else grid[r][c]
    if isinstance(cell, bool) or (np is not None and isinstance(cell, np.bool_)):
        return not bool(cell)
    return cell not in blocked


def bfs_flood_fill(
    grid: GridLike,
    start: Coord,
    blocked: tuple[Any, ...] = DEFAULT_BLOCKED,
    deadline: float | None = None,
    max_cells: int | None = None,
) -> int:
    """Count reachable open cells from start using 4-directional BFS."""
    rows, cols = _grid_dimensions(grid)
    sr, sc = int(start[0]), int(start[1])
    if not _is_open(grid, (sr, sc), rows, cols, blocked):
        return 0

    blocked_set = set(blocked)
    is_np = np is not None and isinstance(grid, np.ndarray)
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
                if isinstance(cell, bool) or (np is not None and isinstance(cell, np.bool_)):
                    if cell:
                        continue
                elif cell in blocked_set:
                    continue
                visited.add(nxt)
                queue.append(nxt)
                count += 1

    return count


def _count_open_neighbors(grid: list[list[int]], x: int, y: int) -> int:
    """Count adjacent open cells around (x, y)."""
    open_count = 0
    for _, dx, dy in DIRECTIONS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < WIDTH and 0 <= ny < HEIGHT and grid[ny][nx] == 0:
            open_count += 1
    return open_count


def _legal_moves(grid: list[list[int]], x: int, y: int) -> list[tuple[str, int, int]]:
    """Return legal (direction, nx, ny) moves from (x, y)."""
    return [
        (direction, x + dx, y + dy)
        for direction, dx, dy in DIRECTIONS
        if 0 <= x + dx < WIDTH and 0 <= y + dy < HEIGHT and grid[y + dy][x + dx] == 0
    ]


def _voronoi_eval(
    grid: list[list[int]],
    my_id: int,
    my_pos: tuple[int, int],
    opp_positions: list[tuple[int, tuple[int, int]]],
    my_first: bool,
    deadline: float,
) -> int:
    """Evaluate board via turn-order Voronoi territory with checkerboard parity."""
    owner = [[-1] * WIDTH for _ in range(HEIGHT)]
    q: deque[tuple[int, int, int]] = deque()

    if my_first:
        mx, my = my_pos
        owner[my][mx] = my_id
        q.append((mx, my, my_id))
    for oid, (ox, oy) in opp_positions:
        owner[oy][ox] = oid
        q.append((ox, oy, oid))
    if not my_first:
        mx, my = my_pos
        owner[my][mx] = my_id
        q.append((mx, my, my_id))

    counts = {my_id: 0}
    parity = {my_id: [0, 0]}
    for oid, _ in opp_positions:
        counts[oid] = 0
        parity[oid] = [0, 0]
    contested = False
    steps = 0

    while q:
        if (steps & 63) == 0 and time.perf_counter() >= deadline:
            raise _SearchTimeout()
        steps += 1
        x, y, pid = q.popleft()
        for _, dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < WIDTH and 0 <= ny < HEIGHT and grid[ny][nx] == 0:
                o = owner[ny][nx]
                if o == -1:
                    owner[ny][nx] = pid
                    counts[pid] += 1
                    parity[pid][(nx + ny) & 1] += 1
                    q.append((nx, ny, pid))
                elif o != pid and (pid == my_id or o == my_id):
                    contested = True

    def _effective_space(pid: int, head: tuple[int, int]) -> int:
        b, w = parity[pid]
        # Checkerboard cap: alternating grid steps limit max Hamiltonian path length.
        needed_first = ((head[0] + head[1] + 1) & 1)
        if needed_first == 0:
            return min(b, w) * 2 + (1 if b > w else 0)
        return min(b, w) * 2 + (1 if w > b else 0)

    my_eff = _effective_space(my_id, my_pos)
    opp_eff = max((_effective_space(oid, opos) for oid, opos in opp_positions), default=0)
    my_raw = counts[my_id]
    opp_raw = max((counts[oid] for oid, _ in opp_positions), default=0)
    open_deg = _count_open_neighbors(grid, *my_pos)

    if contested:
        # Favor Voronoi territory lead, effective parity space, and avoiding 1-exit traps.
        return (my_eff - opp_eff) * 1000 + (my_raw - opp_raw) * 20 + open_deg * 5
    # Sealed chamber: maximize parity-capped survival space and hug walls.
    return (my_eff - opp_eff) * 1000 + my_eff * 20 + (4 - open_deg)


def _alphabeta(
    grid: list[list[int]],
    my_id: int,
    opp_id: int,
    my_pos: tuple[int, int],
    opp_pos: tuple[int, int],
    depth: int,
    alpha: int,
    beta: int,
    maximizing: bool,
    deadline: float,
) -> int:
    """Alpha-beta minimax for 2-player Tron Battle."""
    if time.perf_counter() >= deadline:
        raise _SearchTimeout()

    if maximizing:
        moves = _legal_moves(grid, *my_pos)
        if not moves:
            return -1_000_000 - depth
        if depth == 0:
            return _voronoi_eval(grid, my_id, my_pos, [(opp_id, opp_pos)], True, deadline)
        moves.sort(key=lambda m: _count_open_neighbors(grid, m[1], m[2]), reverse=True)
        best = -10**12
        for _, nx, ny in moves:
            grid[ny][nx] = my_id + 1
            try:
                val = _alphabeta(
                    grid, my_id, opp_id, (nx, ny), opp_pos, depth - 1, alpha, beta, False, deadline
                )
            finally:
                grid[ny][nx] = 0
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    opp_moves = _legal_moves(grid, *opp_pos)
    if not opp_moves:
        return 1_000_000 + depth
    if depth == 0:
        return _voronoi_eval(grid, my_id, my_pos, [(opp_id, opp_pos)], False, deadline)
    opp_moves.sort(key=lambda m: _count_open_neighbors(grid, m[1], m[2]), reverse=True)
    best = 10**12
    for _, ox, oy in opp_moves:
        grid[oy][ox] = opp_id + 1
        try:
            val = _alphabeta(
                grid, my_id, opp_id, my_pos, (ox, oy), depth - 1, alpha, beta, True, deadline
            )
        finally:
            grid[oy][ox] = 0
        if val < best:
            best = val
        if best < beta:
            beta = best
        if alpha >= beta:
            break
    return best


def choose_move(
    grid: list[list[int]],
    my_id: int,
    heads: list[tuple[int, int]],
    alive: list[bool],
    turn_budget_s: float = TURN_BUDGET_S,
) -> str:
    """Choose the best legal move within turn_budget_s."""
    deadline = time.perf_counter() + turn_budget_s
    mx, my = heads[my_id]

    legal_moves = _legal_moves(grid, mx, my)
    if not legal_moves:
        return "UP"
    if len(legal_moves) == 1:
        return legal_moves[0][0]

    best_direction = legal_moves[0][0]

    try:
        # 1. Fast bfs_flood_fill baseline & move ordering (guarantees safe fallback).
        flood_scores: dict[str, int] = {}
        best_flood = -1
        for direction, nx, ny in legal_moves:
            if time.perf_counter() >= deadline:
                break
            space = bfs_flood_fill(grid, (ny, nx), blocked=PLAYER_BLOCKED, deadline=deadline)
            flood_scores[direction] = space
            if space > best_flood:
                best_flood = space
                best_direction = direction

        n = len(heads)
        opp_positions = [
            (i, heads[i])
            for offset in range(1, n)
            for i in [(my_id + offset) % n]
            if alive[i]
        ]
        if not opp_positions or time.perf_counter() >= deadline:
            return best_direction

        ordered_moves = sorted(
            legal_moves,
            key=lambda m: (flood_scores.get(m[0], 0), _count_open_neighbors(grid, m[1], m[2])),
            reverse=True,
        )

        # 2. Iterative-deepening alpha-beta minimax for 2-player games.
        if len(opp_positions) == 1:
            oid, opp_pos = opp_positions[0]
            for max_depth in (1, 3, 5):
                if time.perf_counter() >= deadline:
                    break
                depth_best_dir = best_direction
                depth_best_val = -10**12
                alpha = -10**12
                beta = 10**12
                scored_moves: list[tuple[int, tuple[str, int, int]]] = []
                try:
                    for move in ordered_moves:
                        direction, nx, ny = move
                        grid[ny][nx] = my_id + 1
                        try:
                            val = _alphabeta(
                                grid,
                                my_id,
                                oid,
                                (nx, ny),
                                opp_pos,
                                max_depth,
                                alpha,
                                beta,
                                False,
                                deadline,
                            )
                        finally:
                            grid[ny][nx] = 0
                        scored_moves.append((val, move))
                        if val > depth_best_val:
                            depth_best_val = val
                            depth_best_dir = direction
                        if val > alpha:
                            alpha = val
                    best_direction = depth_best_dir
                    ordered_moves = [m for _, m in sorted(scored_moves, key=lambda x: x[0], reverse=True)]
                    if depth_best_val >= 1_000_000:
                        break
                except _SearchTimeout:
                    break
        else:
            # 3+ player mode: turn-order Voronoi evaluation.
            best_val = -10**12
            for direction, nx, ny in ordered_moves:
                if time.perf_counter() >= deadline:
                    break
                grid[ny][nx] = my_id + 1
                try:
                    val = _voronoi_eval(grid, my_id, (nx, ny), opp_positions, False, deadline)
                finally:
                    grid[ny][nx] = 0
                if val > best_val:
                    best_val = val
                    best_direction = direction
    except _SearchTimeout:
        return best_direction
    except Exception:
        return best_direction

    return best_direction


def main() -> None:
    """Run CodinGame's Tron Battle stdin/stdout game loop."""
    grid: list[list[int]] | None = None
    alive: list[bool] = []
    heads: list[tuple[int, int]] = []

    while True:
        n, p = [int(i) for i in input().split()]
        if grid is None:
            grid = [[0] * WIDTH for _ in range(HEIGHT)]
            alive = [True] * n
            heads = [(0, 0)] * n

        for i in range(n):
            x0, y0, x1, y1 = [int(j) for j in input().split()]
            if x0 == -1:
                if alive[i]:
                    alive[i] = False
                    player_mark = i + 1
                    for r in range(HEIGHT):
                        row = grid[r]
                        for c in range(WIDTH):
                            if row[c] == player_mark:
                                row[c] = 0
            else:
                player_mark = i + 1
                grid[y0][x0] = player_mark
                grid[y1][x1] = player_mark
                heads[i] = (x1, y1)

        print(choose_move(grid, p, heads, alive), flush=True)


if __name__ == "__main__":
    main()
