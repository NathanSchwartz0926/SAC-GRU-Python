# SAC GRU Distribute

PyTorch Soft Actor-Critic (SAC) for a Simulink DLL environment, supporting both feedforward (MLP) and recurrent (GRU) policies with MATLAB-style synchronous parallel episode training.

## Project Layout

```
sac_v2.py                        # MLP SAC training entry point
sac_v2_gru.py                    # GRU SAC training entry point
export_onnx.py                   # Export a checkpoint to ONNX
inference.py                     # Run inference from checkpoint or ONNX

config/
  agent_options.yaml             # Config for sac_v2.py (MLP)
  agent_options_gru.yaml         # Config for sac_v2_gru.py (GRU)

environment/
  QuadNavEnv/                    # Quadrotor navigation environment
    QuadNavEnv.py                # Gymnasium env class (QuadNavEnv)
    sim_model.py                 # Simulink DLL wrapper
    mat_base_class.py            # ctypes struct definitions for the DLL
    reward_fcn.py                # Reward function
    utils.py                     # Math helpers / ctypes utilities
    Duck18_win64.dll             # Simulink-generated DLL (Windows x64)

common/
  env_factory.py                 # Dynamic env loader (reads env.name from YAML)
  agent_opts.py                  # YAML config parser → SimpleNamespace
  network_factory.py             # Build actor / critic networks from config
  sac_networks.py                # MLP policy and Q networks (MATLAB-style)
  matlab_gru_networks.py         # GRU policy and Q networks
  buffers.py                     # Replay buffer (sequential for GRU)
  training_logger.py             # TensorBoard + CSV logger
  checkpoint_io.py               # Numbered checkpoint utilities (MLP only)

model/                           # Saved checkpoints  (*_ep<N>_checkpoint.pt)
onnx/                            # Exported ONNX policies
logs/                            # TensorBoard event files and CSV stats
```

## Setup

```bash
pip install torch numpy gymnasium pyyaml tensorboard onnx onnxruntime
```
Notes: This project works well on python 3.11.0 and torch 2.4.0 + cu124

## Training

```bash
# GRU policy
python sac_v2_gru.py --config config/agent_options_gru.yaml

# MLP policy
python sac_v2.py --config config/agent_options.yaml
```

## Checkpoints (MLP — `sac_v2.py`)

Every `save_frequency` episodes a new numbered file is written — existing files are never overwritten:

```
model/
├── QuadNav_ep000100_checkpoint.pt
├── QuadNav_ep000200_checkpoint.pt
└── ...
```

Each file contains all networks (`soft_q_net1/2`, `target_soft_q_net1/2`, `policy_net`), all optimizers, `log_alpha`, `update_count`, `env_step_count`, and `episode_idx`.

## Continue Training (MLP — `sac_v2.py`)

Three ways to resume — set `resume_checkpoint` in `agent_options.yaml`:

```yaml
runtime:
  # Full continue (all networks + optimizers restored):
  resume_checkpoint: ./model/QuadNav_ep000500_checkpoint.pt

  # Actor warm-start only (critics start fresh):
  resume_checkpoint: ./model/QuadNav_policy.onnx
```

Or use CLI flags (override YAML):

```bash
# Auto-detect the latest numbered checkpoint
python sac_v2.py --continue-train

# Resume from a specific checkpoint file
python sac_v2.py --checkpoint ./model/QuadNav_ep000500_checkpoint.pt
```

CLI `--checkpoint` / `--continue-train` take priority over `resume_checkpoint` in the YAML.

## MLP Networks (`sac_networks.py`)

MATLAB-style architecture — separate state/action branches in the critic, `softplus` std in the actor. Depth is controlled per-network via `num_hidden_layers` in the YAML:

```yaml
actor:
  network:
    type: matlab_mlp_sac
    hidden_dim: 64
    num_hidden_layers: 2   # 1 input-encoding layer + (N-1) body layers

critic:
  network:
    type: matlab_mlp_sac
    hidden_dim: 64
    num_hidden_layers: 2   # 1 branch-encoding layer + (N-1) body layers
```

## Key YAML Options

| Field | Description |
| --- | --- |
| `env.name` | Environment class name (must match folder under `environment/`) |
| `env.num_workers` | Parallel episode workers (training + evaluation) |
| `runtime.mode` | `train` or `test` |
| `runtime.model_path` | Checkpoint path prefix (files become `<prefix>_ep<N>_checkpoint.pt`) |
| `runtime.save_frequency` | Save a new numbered checkpoint every N episodes |
| `runtime.resume_checkpoint` | `*_checkpoint.pt` = full continue; `.onnx` = actor warm-start |
| `evaluation.eval_frequency` | Run parallel evaluation every N episodes (0 = disabled) |
| `evaluation.eval_num_episodes` | Episodes per evaluation run (distributed across `num_workers`) |
| `training.max_episodes` | Total training episodes |
| `training.num_epoch` | Gradient update epochs per learning trigger |
| `training.max_mini_batch_per_epoch` | Mini-batches per epoch (`update_itr = num_epoch × max_mini_batch_per_epoch`) |
| `actor.network.num_hidden_layers` | MLP actor depth (default 2) |
| `critic.network.num_hidden_layers` | MLP critic depth (default 2) |
| `logging.metrics.*` | Toggle individual TensorBoard metrics on/off |

## Export to ONNX

```bash
python export_onnx.py \
  --config config/agent_options_gru.yaml \
  --checkpoint ./model/Quad_Nav_ep000500_checkpoint.pt \
  --output ./onnx/policy.onnx
```

## Inference

```bash
# From checkpoint
python inference.py --config config/agent_options_gru.yaml \
                    --checkpoint ./model/Quad_Nav_ep000500_checkpoint.pt \
                    --episodes 20

# From ONNX
python inference.py --config config/agent_options_gru.yaml \
                    --onnx ./onnx/policy.onnx \
                    --episodes 20
```

## Adding a New Environment

1. Create `environment/<EnvName>/<EnvName>.py` with a Gymnasium-compatible `class <EnvName>`.
2. Set `env.name: <EnvName>` in the YAML config.

`env_factory.py` resolves the class automatically — no code changes required.
