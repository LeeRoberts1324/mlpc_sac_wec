# Frozen Actor Checkpoints

| File | Policy Role | Saved Episode | Action Output |
| :--- | :--- | :---: | :--- |
| `mlpc_sac_deployed.pt` | Highest eligible validation score (`G2-S3`) | 75 | Two normalized cone coordinates |
| `mlpc_sac_median.pt` | Median group winner in validation order | 75 | Two normalized cone coordinates |
| `dc_sac_constrained.pt` | Constrained DC-SAC benchmark policy | 60 | Single normalized current request |

Run `python scripts/verify_checkpoints.py` from the repository root to check the SHA-256 digests in `checksums.sha256` and load each checkpoint on CPU using `weights_only=True`. Every archive stores exactly six keys (`format`, `actor`, `hidden`, `schema`, `episode`, and `policy_role`), where `actor` is the PyTorch state dictionary for `src.rl.sac.Actor` and `schema` records the observation channel order matching `configs/observation.json`.

These files are standalone inference artifacts without replay buffers, optimizer states, or internal training identifiers. Their weights remain tied to the fixed 15 channel normalization defined in `configs/observation.json`, so evaluating a policy on a different physical device requires matching the observation scaling and verifying feasibility under that device's ratings.
