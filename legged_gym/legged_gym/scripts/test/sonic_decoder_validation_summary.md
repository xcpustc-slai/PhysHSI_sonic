# Sonic Decoder Validation Summary

Source log directory:

- `/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run`

Validation command:

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/validate_sonic_decoder.py \
  --log-dir /home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run \
  --save-report /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_validation_report.csv
```

Validated active Sonic observations:

- `token_state`: 64
- `his_base_angular_velocity_10frame_step1`: 30
- `his_body_joint_positions_10frame_step1`: 290
- `his_body_joint_velocities_10frame_step1`: 290
- `his_last_actions_10frame_step1`: 290
- `his_gravity_dir_10frame_step1`: 30

Aligned rows:

- `2231`

Compared frames:

- `2221`

Key result:

- The integrated Python-side Sonic decoder reproduces the original Sonic logged `action` and `q_target` with near machine-precision agreement on this log segment.

Error summary:

- `action_mae`: mean=`0.000000`, std=`0.000000`, max=`0.000001`, p95=`0.000000`
- `action_rmse`: mean=`0.000000`, std=`0.000000`, max=`0.000001`, p95=`0.000001`
- `action_max_abs`: mean=`0.000001`, std=`0.000000`, max=`0.000004`, p95=`0.000002`
- `qtarget_mae`: mean=`0.000000`, std=`0.000000`, max=`0.000000`, p95=`0.000000`
- `qtarget_rmse`: mean=`0.000000`, std=`0.000000`, max=`0.000000`, p95=`0.000000`
- `qtarget_max_abs`: mean=`0.000000`, std=`0.000000`, max=`0.000002`, p95=`0.000001`

Worst frames by `qtarget_max_abs`:

- `input_index=1843`, `target_index=1844`, `action_max=0.000004`, `qtarget_max=0.000002`
- `input_index=1896`, `target_index=1897`, `action_max=0.000003`, `qtarget_max=0.000001`
- `input_index=1898`, `target_index=1899`, `action_max=0.000003`, `qtarget_max=0.000001`
- `input_index=1899`, `target_index=1900`, `action_max=0.000003`, `qtarget_max=0.000001`
- `input_index=1912`, `target_index=1913`, `action_max=0.000003`, `qtarget_max=0.000001`

Saved outputs:

- Report CSV: `/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_validation_report.csv`
- This summary: `/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_validation_summary.md`
