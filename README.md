# locomotion
Learning, Optimization and Fall Prediction for Reliable Bipedal Robot Locomotion using DDPG, Diffusion Policy, DPPO and DSRL.

## DSRL reliability audit branch

This branch contains the Walker2D / DSRL-NA reliability study, including controlled training protocols, analysis code, episode-level results, research notes, and final PBL presentation materials.

### Main directories

- `dsrl_walker_reliability/` — training and evaluation scripts, frozen protocols, upstream DSRL code, raw episode results, integrity checks, and analysis figures.
- `deliverables/dsrl_reliability_audit/` — research conclusions, abstracts, speaker guides, and the final 10-page PBL presentation.
- `deliverables/team3_integrated/` — integrated Team 3 abstract and presentation materials.
- `research/` — locomotion research direction and DPPO / DSRL comparison notes.

Start with [`dsrl_walker_reliability/README.md`](dsrl_walker_reliability/README.md) for the experimental design and reproduction instructions.

Large model checkpoints, replay buffers, local credentials, private meeting records, and desktop working copies are not included. Machine-specific connection details and absolute paths in this public export have been replaced by placeholders; numerical results and checkpoint hashes are unchanged.

New-training-seed confirmation for seeds 5, 6, and 7 is still in progress. This branch does not claim a completed result for that confirmation.
