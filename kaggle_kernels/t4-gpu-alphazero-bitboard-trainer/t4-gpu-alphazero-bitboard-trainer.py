# %% [code]
"""OthelloAI Dojo - Kaggle T4 GPU AlphaZero + Bitboard Trainer.

Features:
  1. Pure 64-bit bitboard Othello engine (100x+ faster than deepcopy/numpy loops).
  2. Fast Stage-1 warm-start via parallel Alpha-Beta heuristic teacher + exact endgame solver.
  3. Stage-2 batched-GPU PUCT MCTS self-play running N games in lockstep to saturate a T4 GPU.
  4. SE-ResNet (Squeeze-and-Excitation + ResNet) with 8x dihedral (D4) symmetry augmentation.
  5. Automated arena evaluation vs Piece-Count Minimax (Depth 4) and Heuristic Minimax (Depth 4 & 5).
  6. Drop-in ONNX export matching Othello-Dojo's [batch_size, 2, 8, 8] -> (policy_logits, value) spec.
"""

from __future__ import annotations

import copy
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
# CONFIGURATION (Tuned for Free Kaggle Tesla T4, ~2-3h end-to-end)
# =============================================================================


@dataclass
class TrainConfig:
    seed: int = 42
    # Architecture (~1.05M params, ~4.2 MB ONNX; drop-in [B, 2, 8, 8] contract)
    num_res_blocks: int = 6
    channels: int = 96

    # Stage 1: CPU Bitboard Alpha-Beta Teacher Warm-Start (set 0 to train pure from scratch)
    warmstart_games: int = 3200
    warmstart_depth: int = 3
    warmstart_endgame_empties: int = 8
    warmstart_epochs: int = 10
    warmstart_lr: float = 2e-3

    # Stage 2: Batched-GPU AlphaZero Self-Play Loop
    alphazero_iters: int = 15
    games_per_iter: int = 384
    parallel_games: int = 128
    mcts_sims: int = 96
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.35
    dirichlet_eps: float = 0.25
    temp_moves: int = 14
    max_replay_positions: int = 240_000
    train_epochs_per_iter: int = 6
    batch_size: int = 512
    lr_start: float = 1e-3
    lr_min: float = 1e-4
    weight_decay: float = 1e-4

    # Evaluation, Resumable Checkpointing & Export
    eval_every_iters: int = 3
    eval_games_per_opponent: int = 40
    output_dir: str = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
    model_pth_name: str = "othello_model_final.pth"
    model_onnx_name: str = "othello_model_final.onnx"
    checkpoint_name: str = "checkpoint_state.pt"
    resume_from_path: Optional[str] = None


# =============================================================================
# 1. ULTRA-FAST 64-BIT BITBOARD ENGINE
# =============================================================================

FULL_MASK = 0xFFFFFFFFFFFFFFFF
NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
NOT_H_FILE = 0x7F7F7F7F7F7F7F7F

INIT_BLACK = (1 << (3 * 8 + 4)) | (1 << (4 * 8 + 3))
INIT_WHITE = (1 << (3 * 8 + 3)) | (1 << (4 * 8 + 4))

CORNER_MASK = (1 << 0) | (1 << 7) | (1 << 56) | (1 << 63)
EDGE_MASK = 0x7E8181818181817E  # Perimeter squares excluding corners

_BYTE_TO_ROW = np.array(
    [[(b >> c) & 1 for c in range(8)] for b in range(256)], dtype=np.float32
)

# Directional helpers: (step_fn) operating on 64-bit Python ints
_DIR_SHIFTS = (
    lambda b: ((b & NOT_H_FILE) << 1) & FULL_MASK,  # E
    lambda b: (b & NOT_A_FILE) >> 1,  # W
    lambda b: (b << 8) & FULL_MASK,  # S
    lambda b: b >> 8,  # N
    lambda b: ((b & NOT_H_FILE) << 9) & FULL_MASK,  # SE
    lambda b: ((b & NOT_A_FILE) << 7) & FULL_MASK,  # SW
    lambda b: (b & NOT_H_FILE) >> 7,  # NE
    lambda b: (b & NOT_A_FILE) >> 9,  # NW
)


def legal_moves_mask(own: int, opp: int) -> int:
    """Kogge-Stone parallel 8-direction legal move generator (returns 64-bit mask)."""
    empty = ~(own | opp) & FULL_MASK
    moves = 0
    for shift in _DIR_SHIFTS:
        candidates = shift(own) & opp
        candidates |= shift(candidates) & opp
        candidates |= shift(candidates) & opp
        candidates |= shift(candidates) & opp
        candidates |= shift(candidates) & opp
        candidates |= shift(candidates) & opp
        moves |= shift(candidates) & empty
    return moves


def apply_bitboard_move(own: int, opp: int, idx: int) -> Tuple[int, int]:
    """Applies move `idx` (0..63) for `own` and returns `(next_own, next_opp)` from opponent view."""
    move_bit = 1 << idx
    flips = 0
    for shift in _DIR_SHIFTS:
        frontier = shift(move_bit) & opp
        if not frontier:
            continue
        ray = frontier
        frontier = shift(frontier) & opp
        while frontier:
            ray |= frontier
            frontier = shift(frontier) & opp
        if shift(ray) & own:
            flips |= ray
    next_own = own | move_bit | flips
    next_opp = opp & ~flips
    return next_opp, next_own


def iter_mask_indices(mask: int) -> List[int]:
    """Yields set bit indices 0..63 using LSB extraction."""
    indices: List[int] = []
    while mask:
        lsb = mask & -mask
        indices.append(lsb.bit_length() - 1)
        mask ^= lsb
    return indices


def bitboard_to_planes(own: int, opp: int) -> np.ndarray:
    """Fast [2, 8, 8] float32 encoding matching Othello-Dojo `boardToTensorData`."""
    own_bytes = np.frombuffer(own.to_bytes(8, "little"), dtype=np.uint8)
    opp_bytes = np.frombuffer(opp.to_bytes(8, "little"), dtype=np.uint8)
    return np.stack([_BYTE_TO_ROW[own_bytes], _BYTE_TO_ROW[opp_bytes]], axis=0)


# Precomputed corner -> X-square pairs for fast heuristic evaluation
_X_SQUARE_CHECKS = (
    (1 << 0, 1 << 9),
    (1 << 7, 1 << 14),
    (1 << 56, 1 << 49),
    (1 << 63, 1 << 54),
)

# Move ordering priority (corners first, X-squares last) for faster alpha-beta cutoffs
_MOVE_ORDER_SCORE = np.full(64, 3, dtype=np.int32)
for _c_idx in (0, 7, 56, 63):
    _MOVE_ORDER_SCORE[_c_idx] = 100
for _e_idx in (2, 3, 4, 5, 16, 24, 32, 40, 23, 31, 39, 47, 58, 59, 60, 61):
    _MOVE_ORDER_SCORE[_e_idx] = 15
for _x_idx in (9, 14, 49, 54):
    _MOVE_ORDER_SCORE[_x_idx] = 0
for _c_adj in (1, 8, 6, 15, 48, 57, 55, 62):
    _MOVE_ORDER_SCORE[_c_adj] = 1


def evaluate_heuristic(own: int, opp: int) -> float:
    """Mirrors Othello-Dojo's `minimax.ts` evaluation function from `own` perspective."""
    diff = own.bit_count() - opp.bit_count()
    corners = ((own & CORNER_MASK).bit_count() - (opp & CORNER_MASK).bit_count()) * 50
    edges = ((own & EDGE_MASK).bit_count() - (opp & EDGE_MASK).bit_count()) * 5
    mob = (
        legal_moves_mask(own, opp).bit_count()
        - legal_moves_mask(opp, own).bit_count()
    ) * 5

    occupied = own | opp
    x_pen = 0
    for corner_bit, x_bit in _X_SQUARE_CHECKS:
        if not (occupied & corner_bit):
            if own & x_bit:
                x_pen -= 30
            elif opp & x_bit:
                x_pen += 30
    return float(diff + corners + edges + mob + x_pen)


def evaluate_piece_diff(own: int, opp: int) -> float:
    """Mirrors `model_eval_kaggle`'s depth-4 piece-count evaluator."""
    return float(own.bit_count() - opp.bit_count())


def alphabeta_bitboard(
    own: int,
    opp: int,
    depth: int,
    alpha: float,
    beta: float,
    use_heuristic: bool = True,
    endgame_empties: int = 0,
) -> Tuple[float, Optional[int]]:
    """Negamax alpha-beta search with move ordering and optional exact endgame solving."""
    empties = 64 - (own | opp).bit_count()
    if empties == 0:
        diff = own.bit_count() - opp.bit_count()
        return (10000.0 if diff > 0 else -10000.0 if diff < 0 else 0.0), None

    moves_mask = legal_moves_mask(own, opp)
    if moves_mask == 0:
        opp_moves = legal_moves_mask(opp, own)
        if opp_moves == 0:
            diff = own.bit_count() - opp.bit_count()
            return (10000.0 if diff > 0 else -10000.0 if diff < 0 else 0.0), None
        val, _ = alphabeta_bitboard(
            opp, own, max(0, depth - 1), -beta, -alpha, use_heuristic, endgame_empties
        )
        return -val, None

    if depth <= 0 and empties > endgame_empties:
        return (
            evaluate_heuristic(own, opp)
            if use_heuristic
            else evaluate_piece_diff(own, opp)
        ), None

    indices = iter_mask_indices(moves_mask)
    if len(indices) > 1:
        indices.sort(key=lambda idx: int(_MOVE_ORDER_SCORE[idx]), reverse=True)

    next_depth = empties if empties <= endgame_empties else depth - 1
    best_val = -1e9
    best_move = indices[0]
    for idx in indices:
        n_own, n_opp = apply_bitboard_move(own, opp, idx)
        val, _ = alphabeta_bitboard(
            n_own, n_opp, next_depth, -beta, -alpha, use_heuristic, endgame_empties
        )
        val = -val
        if val > best_val:
            best_val = val
            best_move = idx
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best_val, best_move


# =============================================================================
# 2. SE-RESNET MODEL & DIHEDRAL (D4) AUGMENTATION
# =============================================================================


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention using ONNX-friendly global mean."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * s


class SEResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + x, inplace=True)


class OthelloSEResNet(nn.Module):
    """Dual-head Policy/Value network matching Othello-Dojo ONNX signature."""

    def __init__(self, num_res_blocks: int = 6, channels: int = 96):
        super().__init__()
        self.conv_in = nn.Conv2d(2, channels, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(channels)
        self.res_blocks = nn.Sequential(
            *[SEResidualBlock(channels) for _ in range(num_res_blocks)]
        )

        # Policy Head
        self.policy_conv = nn.Conv2d(channels, 16, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(16)
        self.policy_fc = nn.Linear(16 * 8 * 8, 64)

        # Value Head
        self.value_conv = nn.Conv2d(channels, 8, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc1 = nn.Linear(8 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.bn_in(self.conv_in(x)), inplace=True)
        x = self.res_blocks(x)

        p = F.relu(self.policy_bn(self.policy_conv(x)), inplace=True)
        policy_logits = self.policy_fc(p.reshape(x.size(0), -1))

        v = F.relu(self.value_bn(self.value_conv(x)), inplace=True)
        v = F.relu(self.value_fc1(v.reshape(x.size(0), -1)), inplace=True)
        value = torch.tanh(self.value_fc2(v))
        return policy_logits, value


def apply_d4_symmetry_batch(
    boards: torch.Tensor, policies: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Applies a random D4 dihedral symmetry across a GPU/CPU mini-batch cleanly."""
    k = random.randint(0, 3)
    flip = random.random() < 0.5
    p_grid = policies.view(-1, 8, 8)
    if k > 0:
        boards = torch.rot90(boards, k, dims=(-2, -1))
        p_grid = torch.rot90(p_grid, k, dims=(-2, -1))
    if flip:
        boards = torch.flip(boards, dims=(-1,))
        p_grid = torch.flip(p_grid, dims=(-1,))
    return boards, p_grid.reshape(-1, 64)


# =============================================================================
# 3. STAGE 1: PARALLEL CPU BITBOARD TEACHER WARM-START
# =============================================================================


def _generate_teacher_game_worker(args: Tuple[int, int, int]) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    seed, teacher_depth, endgame_empties = args
    rng = random.Random(seed)
    own, opp = INIT_BLACK, INIT_WHITE
    current_player = 1  # +1 Black, -1 White

    # Random opening diversity (2..10 half-moves)
    opening_plies = rng.randint(2, 10)
    trajectory: List[Tuple[np.ndarray, int, int]] = []

    for ply in range(128):
        mask = legal_moves_mask(own, opp)
        if mask == 0:
            opp_mask = legal_moves_mask(opp, own)
            if opp_mask == 0:
                break
            own, opp = opp, own
            current_player = -current_player
            continue

        indices = iter_mask_indices(mask)
        if ply < opening_plies and rng.random() < 0.85:
            chosen = rng.choice(indices)
            # Small noise opening isn't added as teacher target unless near teacher quality
            own, opp = apply_bitboard_move(own, opp, chosen)
            current_player = -current_player
            continue

        # Alpha-beta teacher target + soft score target
        val, best_idx = alphabeta_bitboard(
            own,
            opp,
            teacher_depth,
            -1e9,
            1e9,
            use_heuristic=True,
            endgame_empties=endgame_empties,
        )
        assert best_idx is not None
        trajectory.append((bitboard_to_planes(own, opp), best_idx, current_player))

        # Slight exploration 10% of the time in early/mid game to broaden position coverage
        if len(indices) > 1 and rng.random() < 0.10:
            chosen = rng.choice(indices)
        else:
            chosen = best_idx
        own, opp = apply_bitboard_move(own, opp, chosen)
        current_player = -current_player

    # Absolute score from Black's (+1) perspective
    if current_player == 1:
        black_diff = own.bit_count() - opp.bit_count()
    else:
        black_diff = opp.bit_count() - own.bit_count()
    winner = 1.0 if black_diff > 0 else -1.0 if black_diff < 0 else 0.0

    samples: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for planes, best_idx, player_sign in trajectory:
        policy = np.zeros(64, dtype=np.float32)
        policy[best_idx] = 1.0
        samples.append((planes, policy, winner * player_sign))
    return samples


def run_warmstart_generation(cfg: TrainConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_workers = max(1, min(os.cpu_count() or 1, 8))
    tasks = [
        (cfg.seed + i * 7919, cfg.warmstart_depth, cfg.warmstart_endgame_empties)
        for i in range(cfg.warmstart_games)
    ]
    can_fork = os.name != "nt" and "fork" in mp.get_all_start_methods()
    worker_mod = sys.modules.get(_generate_teacher_game_worker.__module__)
    worker_file = getattr(worker_mod, "__file__", None)
    can_spawn = (
        not can_fork
        and num_workers > 1
        and _generate_teacher_game_worker.__module__ != "__main__"
        and isinstance(worker_file, str)
        and os.path.isfile(worker_file)
    )

    mode = "fork" if (can_fork and num_workers > 1) else "spawn" if can_spawn else "sequential"
    print(
        f"[Stage 1] Generating {cfg.warmstart_games} teacher games "
        f"(depth={cfg.warmstart_depth}, endgame={cfg.warmstart_endgame_empties}) "
        f"using {num_workers if mode != 'sequential' else 1} CPU worker(s) [{mode}]...",
        flush=True,
    )
    t0 = time.time()
    all_samples: List[Tuple[np.ndarray, np.ndarray, float]] = []
    report_every = max(1, cfg.warmstart_games // 8)

    if mode in ("fork", "spawn"):
        ctx = mp.get_context(mode)
        with ctx.Pool(num_workers) as pool:
            for idx_done, game_samples in enumerate(
                pool.imap_unordered(_generate_teacher_game_worker, tasks, chunksize=32), start=1
            ):
                all_samples.extend(game_samples)
                if idx_done % report_every == 0 or idx_done == cfg.warmstart_games:
                    print(
                        f"  [Stage 1] {idx_done}/{cfg.warmstart_games} games "
                        f"({len(all_samples):,} states, {time.time() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        for idx_done, task in enumerate(tasks, start=1):
            all_samples.extend(_generate_teacher_game_worker(task))
            if idx_done % report_every == 0 or idx_done == cfg.warmstart_games:
                print(
                    f"  [Stage 1] {idx_done}/{cfg.warmstart_games} games "
                    f"({len(all_samples):,} states, {time.time() - t0:.1f}s)",
                    flush=True,
                )

    boards = np.stack([s[0] for s in all_samples]).astype(np.float32)
    policies = np.stack([s[1] for s in all_samples]).astype(np.float32)
    values = np.array([s[2] for s in all_samples], dtype=np.float32)
    print(
        f"[Stage 1] Generated {len(boards):,} unique teacher states in {time.time() - t0:.1f}s "
        f"({len(boards) * 8:,} effective views with 8x D4 symmetry).",
        flush=True,
    )
    return boards, policies, values


# =============================================================================
# 4. STAGE 2: BATCHED-GPU PUCT MCTS SELF-PLAY
# =============================================================================


class PUCTNode:
    __slots__ = ("own", "opp", "player", "move", "parent", "prior", "visits", "value_sum", "children", "expanded")

    def __init__(
        self,
        own: int,
        opp: int,
        player: int,
        move: int = -1,
        parent: Optional["PUCTNode"] = None,
        prior: float = 1.0,
    ):
        self.own = own
        self.opp = opp
        self.player = player
        self.move = move
        self.parent = parent
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: List[PUCTNode] = []
        self.expanded = False

    def q_from_parent(self) -> float:
        """Expected value from parent's perspective (accounts for turn sign flip)."""
        if self.visits == 0:
            return 0.0
        mean_val = self.value_sum / self.visits
        if self.parent is not None and self.parent.player != self.player:
            return -mean_val
        return mean_val


def _expand_node_with_net_output(
    node: PUCTNode, logits: np.ndarray, value: float, legal_indices: List[int]
) -> float:
    """Expands node children from NN logits and returns terminal/NN value from node.player view."""
    if not legal_indices:
        # Handle pass or terminal
        opp_mask = legal_moves_mask(node.opp, node.own)
        if opp_mask == 0:
            diff = node.own.bit_count() - node.opp.bit_count()
            node.expanded = True
            return 1.0 if diff > 0 else -1.0 if diff < 0 else 0.0
        # Mandatory pass: single child with opposite player and flipped bitboards
        child = PUCTNode(
            own=node.opp,
            opp=node.own,
            player=-node.player,
            move=-1,
            parent=node,
            prior=1.0,
        )
        node.children = [child]
        node.expanded = True
        return -value  # approximate pass evaluation until child expands

    legal_logits = logits[legal_indices]
    legal_logits = legal_logits - np.max(legal_logits)
    exp_logits = np.exp(legal_logits)
    priors = exp_logits / (np.sum(exp_logits) + 1e-8)

    children: List[PUCTNode] = []
    for idx, prior in zip(legal_indices, priors):
        n_own, n_opp = apply_bitboard_move(node.own, node.opp, idx)
        children.append(
            PUCTNode(
                own=n_own,
                opp=n_opp,
                player=-node.player,
                move=idx,
                parent=node,
                prior=float(prior),
            )
        )
    node.children = children
    node.expanded = True
    return float(value)


def _select_leaf(root: PUCTNode, c_puct: float) -> Tuple[PUCTNode, Optional[float]]:
    """Descends PUCT tree to an unexpanded leaf or terminal state."""
    node = root
    while node.expanded:
        if not node.children:
            diff = node.own.bit_count() - node.opp.bit_count()
            return node, (1.0 if diff > 0 else -1.0 if diff < 0 else 0.0)
        if len(node.children) == 1:
            node = node.children[0]
            continue

        sqrt_visits = math.sqrt(max(1, node.visits))
        best_score = -1e9
        best_child = node.children[0]
        for child in node.children:
            u = c_puct * child.prior * sqrt_visits / (1 + child.visits)
            score = child.q_from_parent() + u
            if score > best_score:
                best_score = score
                best_child = child
        node = best_child
    return node, None


def _backprop(leaf: PUCTNode, leaf_value_for_leaf_player: float) -> None:
    leaf_player = leaf.player
    curr: Optional[PUCTNode] = leaf
    while curr is not None:
        curr.visits += 1
        curr.value_sum += (
            leaf_value_for_leaf_player
            if curr.player == leaf_player
            else -leaf_value_for_leaf_player
        )
        curr = curr.parent


@torch.no_grad()
def _batch_evaluate_nodes(
    model: nn.Module,
    nodes: Sequence[PUCTNode],
    device: torch.device,
    cache: Dict[Tuple[int, int], Tuple[np.ndarray, float]],
) -> List[Tuple[np.ndarray, float, List[int]]]:
    """Evaluates uncached leaf nodes in one single GPU batch."""
    results: List[Optional[Tuple[np.ndarray, float, List[int]]]] = [None] * len(nodes)
    uncached_idx: List[int] = []
    uncached_planes: List[np.ndarray] = []

    for i, node in enumerate(nodes):
        legal = iter_mask_indices(legal_moves_mask(node.own, node.opp))
        if not legal:
            results[i] = (np.zeros(64, dtype=np.float32), 0.0, legal)
            continue
        key = (node.own, node.opp)
        cached = cache.get(key)
        if cached is not None:
            results[i] = (cached[0], cached[1], legal)
        else:
            uncached_idx.append(i)
            uncached_planes.append(bitboard_to_planes(node.own, node.opp))

    if uncached_planes:
        tensor = torch.from_numpy(np.stack(uncached_planes)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits_t, vals_t = model(tensor)
        logits_np = logits_t.float().cpu().numpy()
        vals_np = vals_t.squeeze(-1).float().cpu().numpy()

        for batch_pos, orig_i in enumerate(uncached_idx):
            node = nodes[orig_i]
            legal = iter_mask_indices(legal_moves_mask(node.own, node.opp))
            l_arr = logits_np[batch_pos]
            v_val = float(vals_np[batch_pos])
            if len(cache) < 250_000:
                cache[(node.own, node.opp)] = (l_arr, v_val)
            results[orig_i] = (l_arr, v_val, legal)

    return [r for r in results if r is not None]


@torch.no_grad()
def run_batched_mcts_moves(
    model: nn.Module,
    states: List[Tuple[int, int, int]],
    num_sims: int,
    c_puct: float,
    device: torch.device,
    cache: Dict[Tuple[int, int], Tuple[np.ndarray, float]],
    add_dirichlet: bool = False,
    dirichlet_alpha: float = 0.35,
    dirichlet_eps: float = 0.25,
) -> List[Tuple[np.ndarray, List[int]]]:
    """Runs PUCT MCTS across `len(states)` independent games simultaneously on GPU."""
    model.eval()
    roots = [PUCTNode(own, opp, player) for own, opp, player in states]

    # Expand roots in one batched GPU call
    root_evals = _batch_evaluate_nodes(model, roots, device, cache)
    for root, (logits, val, legal) in zip(roots, root_evals):
        v_leaf = _expand_node_with_net_output(root, logits, val, legal)
        if add_dirichlet and len(root.children) > 1:
            noise = np.random.dirichlet([dirichlet_alpha] * len(root.children))
            for child, eps_n in zip(root.children, noise):
                child.prior = (1.0 - dirichlet_eps) * child.prior + dirichlet_eps * float(eps_n)
        _backprop(root, v_leaf)

    # Lockstep simulation waves across all active trees
    for _ in range(num_sims):
        to_eval_idx: List[int] = []
        to_eval_nodes: List[PUCTNode] = []
        for g_idx, root in enumerate(roots):
            leaf, term_val = _select_leaf(root, c_puct)
            if term_val is not None:
                _backprop(leaf, term_val)
            else:
                to_eval_idx.append(g_idx)
                to_eval_nodes.append(leaf)

        if to_eval_nodes:
            leaf_evals = _batch_evaluate_nodes(model, to_eval_nodes, device, cache)
            for node, (logits, val, legal) in zip(to_eval_nodes, leaf_evals):
                v_leaf = _expand_node_with_net_output(node, logits, val, legal)
                _backprop(node, v_leaf)

    outputs: List[Tuple[np.ndarray, List[int]]] = []
    for root in roots:
        pi = np.zeros(64, dtype=np.float32)
        legal = []
        total_visits = 0
        for child in root.children:
            if child.move >= 0:
                pi[child.move] = float(child.visits)
                legal.append(child.move)
                total_visits += child.visits
        if total_visits > 0:
            pi /= float(total_visits)
        outputs.append((pi, legal))
    return outputs


def generate_self_play_games(
    model: nn.Module, cfg: TrainConfig, device: torch.device
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """Plays `cfg.games_per_iter` self-play games using batched lockstep MCTS on GPU."""
    all_samples: List[Tuple[np.ndarray, np.ndarray, float]] = []
    eval_cache: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}
    num_waves = math.ceil(cfg.games_per_iter / cfg.parallel_games)
    total_games_done = 0

    for wave in range(num_waves):
        wave_size = min(cfg.parallel_games, cfg.games_per_iter - total_games_done)
        if wave_size <= 0:
            break
        states: List[Tuple[int, int, int]] = [(INIT_BLACK, INIT_WHITE, 1) for _ in range(wave_size)]
        active = [True] * wave_size
        trajectories: List[List[Tuple[np.ndarray, np.ndarray, int]]] = [[] for _ in range(wave_size)]
        ply = 0

        while any(active):
            active_ids = [i for i in range(wave_size) if active[i]]
            move_indices: List[int] = []
            move_states: List[Tuple[int, int, int]] = []

            for i in active_ids:
                own, opp, player = states[i]
                mask = legal_moves_mask(own, opp)
                if mask == 0:
                    opp_mask = legal_moves_mask(opp, own)
                    if opp_mask == 0:
                        active[i] = False
                    else:
                        states[i] = (opp, own, -player)
                else:
                    move_indices.append(i)
                    move_states.append((own, opp, player))

            if not move_states:
                continue

            mcts_results = run_batched_mcts_moves(
                model=model,
                states=move_states,
                num_sims=cfg.mcts_sims,
                c_puct=cfg.c_puct,
                device=device,
                cache=eval_cache,
                add_dirichlet=True,
                dirichlet_alpha=cfg.dirichlet_alpha,
                dirichlet_eps=cfg.dirichlet_eps,
            )

            for i, (pi, legal) in zip(move_indices, mcts_results):
                own, opp, player = states[i]
                trajectories[i].append((bitboard_to_planes(own, opp), pi, player))
                if ply < cfg.temp_moves:
                    probs = pi[legal]
                    probs = probs / (np.sum(probs) + 1e-8)
                    chosen = int(np.random.choice(legal, p=probs))
                else:
                    best_legal = max(legal, key=lambda idx: pi[idx])
                    chosen = int(best_legal)
                n_own, n_opp = apply_bitboard_move(own, opp, chosen)
                states[i] = (n_own, n_opp, -player)
            ply += 1

        for i in range(wave_size):
            own, opp, player = states[i]
            black_diff = (own.bit_count() - opp.bit_count()) if player == 1 else (opp.bit_count() - own.bit_count())
            winner = 1.0 if black_diff > 0 else -1.0 if black_diff < 0 else 0.0
            for planes, pi, p_sign in trajectories[i]:
                all_samples.append((planes, pi, winner * p_sign))

        total_games_done += wave_size
        print(
            f"    Wave {wave + 1}/{num_waves}: {total_games_done}/{cfg.games_per_iter} games "
            f"({len(all_samples):,} states)",
            flush=True,
        )

    return all_samples


# =============================================================================
# 5. TRAINING, ARENA EVALUATION & ONNX EXPORT
# =============================================================================


def train_on_buffer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    boards: np.ndarray,
    policies: np.ndarray,
    values: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float]:
    """Trains policy + value heads with soft-target CE, MSE, AMP, and D4 augmentation."""
    dataset = TensorDataset(
        torch.from_numpy(boards),
        torch.from_numpy(policies),
        torch.from_numpy(values),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    last_p, last_v = 0.0, 0.0
    for ep in range(epochs):
        model.train()
        p_sum, v_sum, steps = 0.0, 0.0, 0
        for b_x, b_pi, b_val in loader:
            b_x = b_x.to(device, non_blocking=True)
            b_pi = b_pi.to(device, non_blocking=True)
            b_val = b_val.to(device, non_blocking=True)
            b_x, b_pi = apply_d4_symmetry_batch(b_x, b_pi)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, val_pred = model(b_x)
                log_probs = F.log_softmax(logits, dim=1)
                p_loss = -(b_pi * log_probs).sum(dim=1).mean()
                v_loss = F.mse_loss(val_pred.squeeze(-1), b_val)
                loss = p_loss + v_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            p_sum += p_loss.item()
            v_sum += v_loss.item()
            steps += 1
        last_p = p_sum / max(1, steps)
        last_v = v_sum / max(1, steps)
        print(f"    Epoch {ep + 1}/{epochs} -> Policy Loss: {last_p:.4f} | Value Loss: {last_v:.4f}")
    return last_p, last_v


@torch.no_grad()
def evaluate_vs_minimax(
    model: nn.Module,
    device: torch.device,
    num_games: int,
    depth: int,
    use_heuristic: bool,
    mcts_sims: int = 0,
    seed: int = 123,
) -> Tuple[int, int, int, float]:
    """Benchmarks NN (1-ply when mcts_sims==0, or PUCT MCTS) vs Alpha-Beta Minimax."""
    model.eval()
    rng = random.Random(seed)
    wins, draws, losses = 0, 0, 0
    cache: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}

    for g in range(num_games):
        nn_color = 1 if g % 2 == 0 else -1
        own, opp, player = INIT_BLACK, INIT_WHITE, 1
        # Play 2 random opening half-moves on half the games to avoid deterministic mirror loops
        rand_open = 2 if g >= 2 else 0

        for ply in range(128):
            mask = legal_moves_mask(own, opp)
            if mask == 0:
                if legal_moves_mask(opp, own) == 0:
                    break
                own, opp, player = opp, own, -player
                continue

            legal = iter_mask_indices(mask)
            if ply < rand_open:
                chosen = rng.choice(legal)
            elif player == nn_color:
                if mcts_sims > 0:
                    [(pi, _)] = run_batched_mcts_moves(
                        model, [(own, opp, player)], mcts_sims, 1.5, device, cache, add_dirichlet=False
                    )
                    chosen = int(max(legal, key=lambda idx: pi[idx]))
                else:
                    tensor = torch.from_numpy(bitboard_to_planes(own, opp)).unsqueeze(0).to(device)
                    logits, _ = model(tensor)
                    l_np = logits.squeeze(0).cpu().numpy()
                    chosen = int(max(legal, key=lambda idx: l_np[idx]))
            else:
                _, mm_move = alphabeta_bitboard(
                    own, opp, depth, -1e9, 1e9, use_heuristic=use_heuristic, endgame_empties=0
                )
                chosen = mm_move if mm_move is not None else legal[0]

            own, opp = apply_bitboard_move(own, opp, chosen)
            player = -player

        black_diff = (own.bit_count() - opp.bit_count()) if player == 1 else (opp.bit_count() - own.bit_count())
        nn_diff = black_diff * nn_color
        if nn_diff > 0:
            wins += 1
        elif nn_diff == 0:
            draws += 1
        else:
            losses += 1

    win_rate = (wins + 0.5 * draws) / max(1, num_games) * 100.0
    return wins, draws, losses, win_rate


def export_model_onnx(model: nn.Module, onnx_path: str) -> None:
    """Exports trained weights to single-file ONNX compatible with Othello-Dojo."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy_input = torch.zeros((1, 2, 8, 8), dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["board_input"],
        output_names=["policy_logits", "value"],
        dynamic_axes={
            "board_input": {0: "batch_size"},
            "policy_logits": {0: "batch_size"},
            "value": {0: "batch_size"},
        },
    )
    try:
        torch.onnx.export(model_cpu, dummy_input, onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy_input, onnx_path, **export_kwargs)


def save_resume_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    warmstart_done: bool,
    completed_iter: int,
    best_eval_score: float,
    replay_boards: deque[np.ndarray],
    replay_policies: deque[np.ndarray],
    replay_values: deque[np.ndarray],
) -> None:
    """Atomically saves full resumable training state (model, opt, scheduler, replay buffer)."""
    if len(replay_boards) > 0:
        b_arr = np.stack(list(replay_boards)).astype(np.uint8)
        p_arr = np.stack(list(replay_policies)).astype(np.float16)
        v_arr = np.array(list(replay_values), dtype=np.float32)
    else:
        b_arr = np.empty((0, 2, 8, 8), dtype=np.uint8)
        p_arr = np.empty((0, 64), dtype=np.float16)
        v_arr = np.empty((0,), dtype=np.float32)

    payload = {
        "warmstart_done": bool(warmstart_done),
        "completed_iter": int(completed_iter),
        "best_eval_score": float(best_eval_score),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "replay_boards": torch.from_numpy(b_arr),
        "replay_policies": torch.from_numpy(p_arr),
        "replay_values": torch.from_numpy(v_arr),
    }
    tmp_path = ckpt_path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def _restore_checkpoint_if_present(
    cfg: TrainConfig,
    ckpt_default_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    replay_boards: deque[np.ndarray],
    replay_policies: deque[np.ndarray],
    replay_values: deque[np.ndarray],
) -> Tuple[bool, int, float]:
    """Loads explicit or auto-detected resumable checkpoint if available."""
    candidate = cfg.resume_from_path if cfg.resume_from_path else ckpt_default_path
    if not candidate or not os.path.exists(candidate):
        return False, 0, -1.0

    ckpt = torch.load(candidate, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    b_np = ckpt["replay_boards"].cpu().numpy().astype(np.float32)
    p_np = ckpt["replay_policies"].cpu().numpy().astype(np.float32)
    v_np = ckpt["replay_values"].cpu().numpy().astype(np.float32)
    replay_boards.clear()
    replay_policies.clear()
    replay_values.clear()
    for i in range(len(b_np)):
        replay_boards.append(b_np[i])
        replay_policies.append(p_np[i])
        replay_values.append(np.float32(v_np[i]))

    warmstart_done = bool(ckpt.get("warmstart_done", True))
    completed_iter = int(ckpt.get("completed_iter", 0))
    best_eval_score = float(ckpt.get("best_eval_score", -1.0))
    print(
        f"[Resume] Loaded checkpoint from {candidate}: warmstart_done={warmstart_done}, "
        f"completed_iter={completed_iter}, replay={len(replay_boards):,}, best={best_eval_score:.1f}%"
    )
    return warmstart_done, completed_iter, best_eval_score


def run_training_pipeline(cfg: TrainConfig) -> OthelloSEResNet:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    pth_path = os.path.join(cfg.output_dir, cfg.model_pth_name)
    onnx_path = os.path.join(cfg.output_dir, cfg.model_onnx_name)
    ckpt_path = os.path.join(cfg.output_dir, cfg.checkpoint_name)

    replay_boards: deque[np.ndarray] = deque(maxlen=cfg.max_replay_positions)
    replay_policies: deque[np.ndarray] = deque(maxlen=cfg.max_replay_positions)
    replay_values: deque[np.ndarray] = deque(maxlen=cfg.max_replay_positions)

    model = OthelloSEResNet(num_res_blocks=cfg.num_res_blocks, channels=cfg.channels)
    param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr_start, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.alphazero_iters), eta_min=cfg.lr_min
    )

    warmstart_done, completed_iter, best_eval_score = _restore_checkpoint_if_present(
        cfg, ckpt_path, model, optimizer, scheduler, torch.device("cpu"),
        replay_boards, replay_policies, replay_values,
    )

    # Generate CPU warm-start data BEFORE initializing CUDA so Linux fork() stays clean in notebooks
    w_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    if not warmstart_done and cfg.warmstart_games > 0:
        w_data = run_warmstart_generation(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"CPU cores available: {os.cpu_count()}")
    print(f"Model: OthelloSEResNet ({cfg.num_res_blocks} blocks x {cfg.channels} ch, {param_count:,} params)")
    model = model.to(device)
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)

    # --- STAGE 1: Fast Alpha-Beta Teacher Warm-Start ---
    if w_data is not None:
        w_boards, w_policies, w_values = w_data
        ws_opt = torch.optim.AdamW(model.parameters(), lr=cfg.warmstart_lr, weight_decay=cfg.weight_decay)
        train_on_buffer(
            model, ws_opt, w_boards, w_policies, w_values,
            epochs=cfg.warmstart_epochs, batch_size=cfg.batch_size, device=device,
        )
        seed_keep = min(len(w_boards), cfg.max_replay_positions // 3)
        for i in range(seed_keep):
            replay_boards.append(w_boards[i])
            replay_policies.append(w_policies[i])
            replay_values.append(w_values[i])

        w1, d1, l1, wr1 = evaluate_vs_minimax(model, device, 20, depth=4, use_heuristic=False, mcts_sims=0)
        w2, d2, l2, wr2 = evaluate_vs_minimax(model, device, 20, depth=4, use_heuristic=True, mcts_sims=0)
        print(
            f"[Stage 1 Eval] 1-ply vs PieceDiff D4: {w1}-{d1}-{l1} ({wr1:.1f}%) | "
            f"1-ply vs Heuristic D4: {w2}-{d2}-{l2} ({wr2:.1f}%)"
        )
        torch.save(model.state_dict(), pth_path)
        export_model_onnx(model, onnx_path)
        warmstart_done = True
        save_resume_checkpoint(
            ckpt_path, model, optimizer, scheduler, warmstart_done, 0, best_eval_score,
            replay_boards, replay_policies, replay_values,
        )
    elif not warmstart_done:
        warmstart_done = True

    # --- STAGE 2: Batched-GPU AlphaZero Self-Play ---
    for it in range(completed_iter + 1, cfg.alphazero_iters + 1):
        t_iter = time.time()
        print(f"\n[AlphaZero Iter {it}/{cfg.alphazero_iters}] Running {cfg.games_per_iter} parallel MCTS games ({cfg.mcts_sims} sims)...")
        samples = generate_self_play_games(model, cfg, device)
        for planes, pi, val in samples:
            replay_boards.append(planes)
            replay_policies.append(pi)
            replay_values.append(np.float32(val))

        sp_time = time.time() - t_iter
        print(
            f"  Self-play collected {len(samples):,} states in {sp_time:.1f}s "
            f"({len(samples) / max(1e-3, sp_time):.0f} pos/s). Buffer: {len(replay_boards):,}"
        )

        buf_x = np.stack(list(replay_boards)).astype(np.float32)
        buf_pi = np.stack(list(replay_policies)).astype(np.float32)
        buf_v = np.array(list(replay_values), dtype=np.float32)

        train_on_buffer(
            model, optimizer, buf_x, buf_pi, buf_v,
            epochs=cfg.train_epochs_per_iter, batch_size=cfg.batch_size, device=device,
        )
        scheduler.step()

        if it % cfg.eval_every_iters == 0 or it == cfg.alphazero_iters:
            n_eval = cfg.eval_games_per_opponent
            w_pd, d_pd, l_pd, wr_pd = evaluate_vs_minimax(model, device, n_eval, depth=4, use_heuristic=False, mcts_sims=0)
            w_h4_1p, d_h4_1p, l_h4_1p, wr_h4_1p = evaluate_vs_minimax(model, device, n_eval, depth=4, use_heuristic=True, mcts_sims=0)
            w_h4_m, d_h4_m, l_h4_m, wr_h4_m = evaluate_vs_minimax(model, device, min(20, n_eval), depth=4, use_heuristic=True, mcts_sims=64)
            w_h5_m, d_h5_m, l_h5_m, wr_h5_m = evaluate_vs_minimax(model, device, min(20, n_eval), depth=5, use_heuristic=True, mcts_sims=64)
            print(
                f"  [Benchmark Iter {it}]\n"
                f"    1-ply NN vs PieceDiff Minimax D4 : {w_pd}-{d_pd}-{l_pd} ({wr_pd:.1f}%)\n"
                f"    1-ply NN vs Heuristic Minimax D4 : {w_h4_1p}-{d_h4_1p}-{l_h4_1p} ({wr_h4_1p:.1f}%)\n"
                f"    MCTS(64) vs Heuristic Minimax D4 : {w_h4_m}-{d_h4_m}-{l_h4_m} ({wr_h4_m:.1f}%)\n"
                f"    MCTS(64) vs Heuristic Minimax D5 : {w_h5_m}-{d_h5_m}-{l_h5_m} ({wr_h5_m:.1f}%)"
            )
            composite = 0.5 * wr_h4_1p + 0.5 * wr_h5_m
            if composite >= best_eval_score:
                best_eval_score = composite
                torch.save(model.state_dict(), pth_path)
                export_model_onnx(model, onnx_path)
                print(f"  Saved improved checkpoint -> {onnx_path} (composite score: {composite:.1f}%)")

        save_resume_checkpoint(
            ckpt_path, model, optimizer, scheduler, warmstart_done, it, best_eval_score,
            replay_boards, replay_policies, replay_values,
        )

    if not os.path.exists(onnx_path):
        torch.save(model.state_dict(), pth_path)
        export_model_onnx(model, onnx_path)
    return model


if __name__ == "__main__":
    config = TrainConfig()
    run_training_pipeline(config)
