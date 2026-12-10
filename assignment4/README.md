# Assignment 4: DQN vs PPO on Ms. Pac-Man

## Reproduce

```sh
uv sync
cd assignment4
python train.py     # all Part 2 + Part 3 training runs   -> out/runs/<run>/
python eval.py      # all evaluations + random baseline    -> out/runs/<run>/eval_*
python analyze.py   # summary tables and figures           -> out/runs/*.csv, out/figures/
```

All scripts skip work that is already finished, so they can be stopped and rerun.
`SMOKE = True` in `config.py` runs a tiny version of everything into `out/runs_smoke/`.
All generated output is in `out/` (git-ignored).
`python config.py` prints how many runs and evaluations there are.

## Files

| File | Contents |
|---|---|
| `config.py` | seeds, budgets, settings A–D, hyperparameters, Part 3 sweeps, the run and evaluation lists |
| `envs.py` | wrappers (maze select, step penalty, success/failure/timeout) and `make_env` |
| `utils.py` | playing and summarising evaluation episodes, file helpers, worker pool |
| `train.py` / `eval.py` | training / evaluation; output files are listed in each docstring |
| `analyze.py` | Part 2 and Part 3 tables, learning curves, diagnostic table |
| `gifs.py` | annotated GIFs of single games |

Run names are `<setting>_<algo>_seed<seed>_<tag>`.
Every figure has a `.sources.txt` file listing the runs it was drawn from.
Traces: `utils.load_trace(run_dir, "eval_A_greedy", eval_seed, episode)` returns the recorded
steps of one evaluation episode. `gifs.record_episode` replays one as an annotated GIF.
