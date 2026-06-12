# SAC Ball Balance (MATLAB-style)

PyTorch Soft Actor-Critic for the ball balance Simulink DLL environment, with MATLAB-style sync parallel episode training.

## Layout

```
ball_balance_env.py          # Gymnasium env (Ball_balance_env_win64.dll)
Ball_balance_env_win64.dll   # place next to ball_balance_env.py
sac_v2.py                    # feedforward SAC
sac_v2_gru.py                # GRU recurrent SAC
agent_options.yaml           # config for sac_v2
agent_options_gru.yaml       # config for sac_v2_gru
common/                      # env factory, networks, buffer, logging, YAML loader
```

## Run

```bash
pip install torch numpy gymnasium pyyaml tensorboard

python sac_v2.py
python sac_v2_gru.py
```

Edit `agent_options.yaml` or `agent_options_gru.yaml` for workers, hyperparameters, and `runtime.mode` (`train` / `test`).
