# Othello Agent — Kaggle T4 AlphaZero & Bitboard Trainer

Training, evaluation, and ONNX export pipeline powering the neural network AI in [Othello-Dojo](https://github.com/Agrannya-Singh/Othello-Dojo).

## Key Files

| File | Purpose |
|---|---|
| `othello_alphazero_kaggle_t4.py` | Standalone 64-bit bitboard Othello engine, Alpha-Beta warm-start teacher + exact endgame solver, batched-GPU PUCT MCTS self-play, `OthelloSEResNet` (`6` SE-ResNet blocks × `96` channels), resumable checkpoints, Minimax benchmarks, and ONNX export |
| `othello_alphazero_kaggle_t4.ipynb` | Ready-to-upload Kaggle GPU notebook wrapping the training pipeline and 100-game evaluation |
| `kaggle_kernels/t4-gpu-alphazero-bitboard-trainer/` | Exact snapshot + `kernel-metadata.json` of the published [Kaggle T4 GPU AlphaZero + Bitboard Trainer](https://www.kaggle.com/code/agrannyasingh/t4-gpu-alphazero-bitboard-trainer) (`v1`, `NvidiaTeslaT4`) |
| `othello_model_final.onnx` / `.pth` | Exported ONNX graph and PyTorch state dict |

## Training Pipeline

1. **64-bit Bitboard Engine:** Parallel Kogge-Stone legal-move generation and bitwise flips without board deep-copies.
2. **Stage 1 — Teacher Warm-Start:** Generates initial game data in parallel across CPU workers using Depth-3 heuristic Alpha-Beta search + exact endgame solving (`<= 8` empty squares), multiplied by 8× dihedral ($D_4$) symmetry during training.
3. **Stage 2 — Batched-GPU AlphaZero Self-Play:** Runs 128 parallel games in lockstep (`96` PUCT MCTS simulations/move) so leaf evaluations batch into a single GPU forward pass per simulation wave, training on soft visit-count policy targets ($\pi$) and game outcomes ($z$).
4. **Resumable Checkpoints:** Saves `checkpoint_state.pt` atomically after Stage 1 and every AlphaZero iteration (`warmstart_done`, `completed_iter`, `best_eval_score`, model/optimizer/scheduler states, and replay buffer).
5. **ONNX Export Contract:** Exports opset-14 single-file ONNX matching `Othello-Dojo` (`board_input` `['batch_size', 2, 8, 8]` → `policy_logits` `['batch_size', 64]`, `value` `['batch_size', 1]`).

## Quick Start

### Kaggle (Recommended)
Published kernel: **[T4 GPU AlphaZero + Bitboard Trainer](https://www.kaggle.com/code/agrannyasingh/t4-gpu-alphazero-bitboard-trainer)** (`agrannyasingh/t4-gpu-alphazero-bitboard-trainer`, snapshot stored in `kaggle_kernels/t4-gpu-alphazero-bitboard-trainer/`).

1. Upload `othello_alphazero_kaggle_t4.ipynb` (or copy/fork the published Kaggle kernel) with **Accelerator: GPU T4**.
2. Click **Run All** (automatically saves and resumes from `/kaggle/working/checkpoint_state.pt`).
3. Download `/kaggle/working/othello_model_final.onnx` and place it at `Othello-Dojo/public/models/othello_model_final.onnx`.

### Local Python
```bash
pip install -r requirements.txt
python othello_alphazero_kaggle_t4.py
```
