# Release checks and provenance

## Verified against the archive

| Item | Evidence and verification scope |
| --- | --- |
| Dataset | The experiment archive reports the LeRobot PushT snapshot as 206 episodes, 25,650 frames and 10 Hz. The same counts were verified in [public dataset metadata](https://huggingface.co/datasets/lerobot/pusht/resolve/main/meta/info.json). The dataset payload is excluded. |
| Formal100 protocol | Part 011, DP-E0341 and DP-E0349–0350, archive evidence 087–088. Recorded CLI: seed 3000, 100 synchronous one-environment rollouts and a 300-step cap. The archived test records describe a shared panel. The initial-state vectors were unavailable for an independent equality check. Success uses the environment flag, with geometric coverage greater than 0.95 in the archived replay check and the [Gym-PushT 0.1.8 source](https://raw.githubusercontent.com/huggingface/gym-pusht/v0.1.8/gym_pusht/envs/pusht.py). |
| Formal results | DP-E0269, DP-E0317, DP-E0341 and DP-E0349–0350. The published table is an archive-backed aggregate, including Official 59/100 and E20 BS128 at 250K 78/100. Filename numbers 087 and 088 refer to original experiment archive attachments. |
| Paired significance | Archived discordant counts, DP-E0341–0351. The offline script reproduced Holm p = 0.046262 for Official versus E20-250K and p = 0.366234 for E20-200K versus E20-250K. Bootstrap intervals are recorded estimates. |
| E20 validation loss | Archive text attachment 087, DP-E0341. Extracted step 200000 = 0.1634 and step 250000 = 0.2199. The observed success change on the reused panel was 69/100 to 78/100. |
| Early results | Per-episode successes and rewards extracted from original JSON attachments 024–026, 045 and 056–057. The row index is local to each run. These are earlier protocols. |
| Ground-truth replay | Wrapper source from Part 010 (DP-E0300–0301). Part 011 (DP-E0333/0335) records E15-175K success and E15-200K failure at Seed 3000. The 175K rollout produced data before the original script failed during summary generation. Archived figure and summary are included. |
| Demo clips | Original simulated rollouts 046 and 049 from the early BS8/175K branch. Both decoded fully during release verification. H.264, 96 × 96, 10 FPS, 300 frames (failure) and 190 frames (success). |

## Access and reproduction boundaries

- Historical closed-loop evaluation loaded the exported checkpoint from disk. The release did not rerun model inference.
- The offline paired tests are directly runnable from the package. PyPI confirms the listed dependency versions exist and the PushT extra is defined. All three shell scripts passed Bash syntax checks, both Python files passed parsing, and the ZIP passed a byte-for-byte comparison with the staged files. No fresh dependency installation, rollout or training was run for this release. Treat the CLI instructions as an adaptation of the recorded experiment commands.
- Missing from the readable sources used for this release: complete E12/E15/E19/E20 training and resume snapshots, the complete dependency lock and upstream commit identity, the final server-side end-to-end replay runner, original replay trajectory/action CSVs, original Formal100 per-episode matched matrix, full training logs, and original formal evaluation videos. Some are described in archived terminal evidence. Their present server-side status remains unconfirmed.
- The public team repository's complete `main` tree listed no `AGENTS.md`. The local research archives inspected likewise supplied no applicable project `AGENTS.md`. The existing PushT README's project context and parent link are retained in the proposed replacement.
- [LeRobot](https://api.github.com/repos/huggingface/lerobot/license) and [Gym-PushT](https://api.github.com/repos/huggingface/gym-pusht/license) report Apache-2.0. This release refers to them as dependencies and includes no upstream source tree, dataset payload or checkpoint weights. The charts and clips come from project experiment records. The team repository did not declare a license in its public metadata. No new license is assigned here.
- Selected text and media metadata were screened for credentials, private paths, host identifiers and unrelated logs. The intentionally public Hub account and model identifier are retained. No raw machine logs, dataset, weights, virtual environment, cache or Git metadata are packaged.

