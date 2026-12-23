# File manifest

```text
dp-dppo/pusht/
├── .gitignore
├── FILE_MANIFEST.md
├── README.md
├── RELEASE_CHECKS.md
├── analysis/
│   ├── ground_truth_wrapper.py
│   └── paired_tests.py
├── configs/
│   └── early_policy_fields.json
├── demo/
│   ├── bs8_175k_failure.mp4
│   └── bs8_175k_success.mp4
├── evaluation/
│   └── evaluate.sh
├── figures/
│   ├── e15_coverage.png
│   ├── e20_validation_loss.png
│   └── formal100_success_ci.png
├── requirements.txt
├── results/
│   ├── e20_validation_loss.csv
│   ├── formal100.csv
│   ├── historical/
│   │   ├── action_steps_2.csv
│   │   ├── action_steps_4.csv
│   │   ├── action_steps_8.csv
│   │   ├── bs8_175k.csv
│   │   ├── official_50.csv
│   │   └── scratch_20k.csv
│   ├── paired_counts.csv
│   └── replay_summary.csv
└── scripts/
    ├── run_checkpoint_reload.sh
    └── run_training.sh
```

26 files.

| File | Purpose |
| --- | --- |
| `.gitignore` | Excludes generated evaluation outputs, datasets, environments, caches and weight files. |
| `FILE_MANIFEST.md` | Complete tree and file-by-file inventory. |
| `README.md` | Full English project description, results and reproduction instructions. |
| `RELEASE_CHECKS.md` | Evidence, verification scope, external access, gaps and attribution. |
| `analysis/ground_truth_wrapper.py` | Archived Gymnasium wrapper to expose simulator geometry and poses in step metrics. |
| `analysis/paired_tests.py` | Offline exact McNemar tests and Holm correction from archived paired counts. |
| `configs/early_policy_fields.json` | Allowlisted early Diffusion Policy fields for inspection. |
| `demo/bs8_175k_failure.mp4` | Early BS8/175K failed rollout. |
| `demo/bs8_175k_success.mp4` | Early BS8/175K successful rollout. |
| `evaluation/evaluate.sh` | Runs LeRobot closed-loop evaluation with the archived formal settings by default. |
| `figures/e15_coverage.png` | Archived Ground-truth Coverage curves for two E15 Seed 3000 replays. |
| `figures/e20_validation_loss.png` | E20 validation curve rendered from extracted archive values. |
| `figures/formal100_success_ci.png` | Eight formal success rates with marginal 95% intervals. |
| `requirements.txt` | Project dependency pins to complement a compatible CUDA/PyTorch stack. |
| `results/e20_validation_loss.csv` | Validation loss by recorded E20 optimizer step. |
| `results/formal100.csv` | Formal100 counts, reward summaries and recorded intervals. |
| `results/historical/action_steps_2.csv` | Early fixed-checkpoint evaluation using a two-action chunk. |
| `results/historical/action_steps_4.csv` | Early fixed-checkpoint evaluation using a four-action chunk. |
| `results/historical/action_steps_8.csv` | Early fixed-checkpoint evaluation using an eight-action chunk. |
| `results/historical/bs8_175k.csv` | Per-episode results from the early BS8 continuation. |
| `results/historical/official_50.csv` | Per-episode results from the early official checkpoint evaluation. |
| `results/historical/scratch_20k.csv` | Per-episode results from the first 20K scratch checkpoint evaluation. |
| `results/paired_counts.csv` | Discordant successes for the two paired test families. |
| `results/replay_summary.csv` | E15 replay endpoint metrics and event cross-references. |
| `scripts/run_checkpoint_reload.sh` | Archived five-update checkpoint reload and short inference check. |
| `scripts/run_training.sh` | Archived tmux launcher adapted to accept a local training configuration path. |
