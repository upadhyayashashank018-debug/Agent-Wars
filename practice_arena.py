"""Fast 4-player grid coin-collection simulator for benchmarking bots.

Pits `StarterAgent` (from `starter_agent.py`) against `GreedyBot` and two
`RandomBot` opponents across 200 matches, reporting win rates, average turn
time (ms), and crash count.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any

import numpy as np

from starter_agent import StarterAgent

Coord = tuple[int, int]
MOVES: dict[str, Coord] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
    "STAY": (0, 0),
}
MOVE_ORDER = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")


@dataclass(frozen=True)
class CoinGridState:
    """Immutable-friendly state for a 4-player coin-collection grid game."""

    grid: np.ndarray
    positions: tuple[Coord, ...]
    scores: tuple[int, ...]
    coins: dict[Coord, int]
    ply: int
    max_plies: int
    turn_limit_s: float = 0.02

    @property
    def current_player(self) -> int:
        return self.ply % len(self.positions)

    def is_terminal(self) -> bool:
        return self.ply >= self.max_plies or len(self.coins) == 0

    def legal_moves(self) -> list[str]:
        if self.is_terminal():
            return []
        rows, cols = self.grid.shape
        r, c = self.positions[self.current_player]
        occupied = {
            pos for idx, pos in enumerate(self.positions) if idx != self.current_player
        }
        moves: list[str] = []
        for name in MOVE_ORDER:
            dr, dc = MOVES[name]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and self.grid[nr, nc] == 0:
                if name == "STAY" or (nr, nc) not in occupied:
                    moves.append(name)
        return moves if moves else ["STAY"]

    def apply_move(self, move: str) -> CoinGridState:
        player = self.current_player
        dr, dc = MOVES.get(move, (0, 0))
        r, c = self.positions[player]
        nr, nc = r + dr, c + dc
        rows, cols = self.grid.shape

        if not (0 <= nr < rows and 0 <= nc < cols) or self.grid[nr, nc] != 0:
            nr, nc = r, c

        new_pos = (nr, nc)
        new_positions = list(self.positions)
        new_positions[player] = new_pos

        new_scores = list(self.scores)
        new_coins = self.coins
        if new_pos in self.coins:
            new_coins = dict(self.coins)
            new_scores[player] += new_coins.pop(new_pos)

        return CoinGridState(
            grid=self.grid,
            positions=tuple(new_positions),
            scores=tuple(new_scores),
            coins=new_coins,
            ply=self.ply + 1,
            max_plies=self.max_plies,
            turn_limit_s=self.turn_limit_s,
        )

    def evaluate(self, player: int) -> float:
        """Return score lead over the strongest opponent plus coin proximity."""
        my_score = self.scores[player]
        best_opp = max(
            s for idx, s in enumerate(self.scores) if idx != player
        )
        lead = float(my_score - best_opp)
        if not self.coins:
            return lead * 10.0

        pr, pc = self.positions[player]
        nearest_dist = min(abs(pr - cr) + abs(pc - cc) for cr, cc in self.coins)
        return (lead * 10.0) + (1.0 / (1.0 + nearest_dist))

    # Generic spatial hooks consumed by StarterAgent's A*/BFS bonus.
    def agent_pos(self, player: int) -> Coord:
        return self.positions[player]

    def target_positions(self) -> list[Coord]:
        return list(self.coins.keys())


class RandomBot:
    """Baseline bot choosing uniformly among legal moves."""

    def __init__(self, name: str = "RandomBot", seed: int | None = None) -> None:
        self.name = name
        self.rng = random.Random(seed)

    def choose_move(self, state: CoinGridState) -> str:
        moves = state.legal_moves()
        return self.rng.choice(moves) if moves else "STAY"


class GreedyBot:
    """Baseline bot moving toward the nearest coin by Manhattan distance."""

    def __init__(self, name: str = "GreedyBot", seed: int | None = None) -> None:
        self.name = name
        self.rng = random.Random(seed)

    def choose_move(self, state: CoinGridState) -> str:
        moves = state.legal_moves()
        if not moves:
            return "STAY"
        if not state.coins:
            return self.rng.choice(moves)

        r, c = state.positions[state.current_player]
        best_move = moves[0]
        best_score = float("-inf")

        for move in moves:
            dr, dc = MOVES[move]
            nr, nc = r + dr, c + dc
            immediate = state.coins.get((nr, nc), 0)
            nearest = min(abs(nr - cr) + abs(nc - cc) for cr, cc in state.coins)
            score = (immediate * 100.0) - nearest - (0.5 if move == "STAY" else 0.0)
            if score > best_score:
                best_score = score
                best_move = move
        return best_move


def build_arena_map(
    size: int = 11,
    num_coins: int = 22,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, tuple[Coord, ...], dict[Coord, int]]:
    """Create a 4-player grid with symmetric obstacles and scattered coins."""
    rand = rng if rng is not None else random
    grid = np.zeros((size, size), dtype=np.int8)

    # Place deterministic inner walls that create detours around quadrants.
    walls = [
        (2, 3), (2, 4), (3, 2),
        (2, size - 4), (2, size - 5), (3, size - 3),
        (size - 3, 3), (size - 3, 4), (size - 4, 2),
        (size - 3, size - 4), (size - 3, size - 5), (size - 4, size - 3),
        (size // 2, 2), (size // 2, size - 3),
        (2, size // 2), (size - 3, size // 2),
    ]
    for wr, wc in walls:
        grid[wr, wc] = 1

    starts: tuple[Coord, ...] = (
        (0, 0),
        (0, size - 1),
        (size - 1, 0),
        (size - 1, size - 1),
    )
    occupied = set(starts)
    open_cells = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if grid[r, c] == 0 and (r, c) not in occupied
    ]
    rand.shuffle(open_cells)

    coins: dict[Coord, int] = {}
    center = (size // 2, size // 2)
    if grid[center] == 0 and center not in occupied:
        coins[center] = 3

    for pos in open_cells:
        if len(coins) >= num_coins:
            break
        if pos in coins:
            continue
        # Bonus coins near the center encourage contested mid-board play.
        dist_center = abs(pos[0] - center[0]) + abs(pos[1] - center[1])
        coins[pos] = 2 if dist_center <= 2 else 1

    return grid, starts, coins


def run_practice_arena(
    num_matches: int = 200,
    max_rounds: int = 35,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run `num_matches` 4-player matches and return aggregate statistics."""
    rng = random.Random(seed)
    starter = StarterAgent(
        name="StarterAgent",
        turn_limit_s=0.02,
        max_depth=2,
        mc_simulations=0,
        seed=seed,
    )
    greedy = GreedyBot(name="GreedyBot", seed=seed + 1)
    rand1 = RandomBot(name="RandomBot_1", seed=seed + 2)
    rand2 = RandomBot(name="RandomBot_2", seed=seed + 3)

    roster = [starter, greedy, rand1, rand2]
    names = [bot.name for bot in roster]

    wins = {name: 0.0 for name in names}
    outright_wins = {name: 0 for name in names}
    total_scores = {name: 0 for name in names}
    turn_times_s = {name: 0.0 for name in names}
    turn_counts = {name: 0 for name in names}
    crashes = {name: 0 for name in names}

    vs_random_wins = 0.0
    vs_random_games = 0
    vs_greedy_wins = 0.0

    for match_idx in range(num_matches):
        grid, starts, coins = build_arena_map(size=11, num_coins=22, rng=rng)
        state = CoinGridState(
            grid=grid,
            positions=starts,
            scores=(0, 0, 0, 0),
            coins=coins,
            ply=0,
            max_plies=max_rounds * 4,
            turn_limit_s=0.02,
        )

        # Rotate starting seats fairly across matches.
        seat_offset = match_idx % 4
        seated_bots = [roster[(i - seat_offset) % 4] for i in range(4)]

        while not state.is_terminal():
            player_idx = state.current_player
            bot = seated_bots[player_idx]
            legal = state.legal_moves()

            t0 = time.perf_counter()
            try:
                move = bot.choose_move(state)
                if move not in legal:
                    move = legal[0]
            except Exception:
                crashes[bot.name] += 1
                move = legal[0]
            elapsed = time.perf_counter() - t0

            turn_times_s[bot.name] += elapsed
            turn_counts[bot.name] += 1
            state = state.apply_move(move)

        score_by_name = {
            seated_bots[i].name: state.scores[i] for i in range(4)
        }
        max_score = max(score_by_name.values())
        winners = [n for n, s in score_by_name.items() if s == max_score]

        for name in names:
            total_scores[name] += score_by_name[name]
        for w in winners:
            wins[w] += 1.0 / len(winners)
        if len(winners) == 1:
            outright_wins[winners[0]] += 1

        starter_score = score_by_name["StarterAgent"]
        greedy_score = score_by_name["GreedyBot"]
        if starter_score > greedy_score:
            vs_greedy_wins += 1.0
        elif starter_score == greedy_score:
            vs_greedy_wins += 0.5

        for r_name in ("RandomBot_1", "RandomBot_2"):
            vs_random_games += 1
            if starter_score > score_by_name[r_name]:
                vs_random_wins += 1.0
            elif starter_score == score_by_name[r_name]:
                vs_random_wins += 0.5

    crashes["StarterAgent"] += starter.crash_count
    total_crashes = sum(crashes.values())
    vs_random_win_rate = (vs_random_wins / vs_random_games) * 100.0
    vs_greedy_win_rate = (vs_greedy_wins / num_matches) * 100.0

    results = {
        "matches": num_matches,
        "wins": wins,
        "outright_wins": outright_wins,
        "avg_scores": {n: total_scores[n] / num_matches for n in names},
        "avg_turn_ms": {
            n: (turn_times_s[n] / max(1, turn_counts[n])) * 1000.0 for n in names
        },
        "crashes": crashes,
        "total_crashes": total_crashes,
        "starter_vs_random_pct": vs_random_win_rate,
        "starter_vs_greedy_pct": vs_greedy_win_rate,
    }

    if verbose:
        print(f"=== AgentWars 4-Player Coin Arena ({num_matches} matches) ===")
        print(f"{'Bot':<14} {'Win Rate':>10} {'Avg Score':>11} {'Avg Turn (ms)':>15} {'Crashes':>9}")
        print("-" * 64)
        for name in names:
            win_pct = (wins[name] / num_matches) * 100.0
            print(
                f"{name:<14} {win_pct:>9.2f}% "
                f"{results['avg_scores'][name]:>11.2f} "
                f"{results['avg_turn_ms'][name]:>14.3f} "
                f"{crashes[name]:>9d}"
            )
        print("-" * 64)
        print(f"StarterAgent vs RandomBot (pairwise): {vs_random_win_rate:.2f}%")
        print(f"StarterAgent vs GreedyBot (pairwise): {vs_greedy_win_rate:.2f}%")
        print(f"Total Crashes: {total_crashes}")

    return results


if __name__ == "__main__":
    run_practice_arena()
