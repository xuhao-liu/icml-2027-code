# What Is One Replay Worth?

[Manuscript (r2)](https://github.com/xuhao-liu/icml-2027-paper/blob/main/humanoid-replay/main.pdf)

## Plot the saved measurements

From this directory, with NumPy and Matplotlib installed, run

```sh
cd analysis
python figs8.py
python figs9.py
python figs10.py
```

The plots go to `analysis/fig/`. The manuscript uses theory8, budget9, drift9, budget10 and drift10. These scripts read compact inputs from `analysis/data/` and run without a simulator.

## Locate an experiment

- [pilot31](icml_exec_rate/pilot31/) contains the three blind tests. Start with [the third protocol](icml_exec_rate/pilot31/PROTOCOL3.md) and [the recorded deviations](icml_exec_rate/pilot31/DEVIATIONS.md). The editor is in `edit7.py`, the queue generator in `mkq3.py`, and the analysis in `verdict3.py` and `tab10.py`.
- Earlier pilot directories contain shared imports, development experiments, and baselines. JSON files include saved measurements. The experimental shell scripts preserve original paths, device settings and queue operations. Inspect them and adapt paths before running.
- [rejoin_learn_20261222](rejoin_learn_20261222/) contains the local simulator and policy adapters imported through the original Python launcher.

Full simulations require the original motion data, Unitree G1 assets, HoloMotion and Humanoid-GPT policies, response checkpoints, PyTorch, MuJoCo Warp and ONNX. Large datasets, model binaries, installed packages and raw logs are excluded. The snapshot covers r2. Work in progress for r3 is separate.

## Verify frozen files

Run `python verify_freezes.py` here. For each SHA-256 manifest this checks the source, protocols, settings and queues. The first two tests used the older core5.py in frozen1229 and frozen1229b. The original queue for test three is q3c_frozen.txt. The script skips external data and model files.
