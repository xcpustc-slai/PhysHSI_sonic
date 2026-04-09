# Sonic Encoder + Decoder Validation

## Inputs
- log_dir: `/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run`
- reference_root: `/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/reference/example`
- selected_play_segment_positions: `1583..2079`
- selected_play_segment_log_indices: `1583..2079`
- selected_motion: `dance_in_da_party_001__A464_M`
- selected_heading_init_log_index: `0`

## Assumptions
- This log was recorded without `--target-motion-logfile`, so frame alignment is inferred.
- The active play segment is assumed to start from reference frame 0 and advance by 1 frame per control tick.
- This assumption is strongly supported here because the best-matching clip has the same length as the play segment and yields near-machine-precision errors.

## Candidate Ranking
- `dance_in_da_party_001__A464_M` @ init_log_index `0`: token_mae_mean=0.000000, token_max_abs_mean=0.000000, token_max_abs_max=0.000000
- `dance_in_da_party_001__A464_M` @ init_log_index `1583`: token_mae_mean=0.005040, token_max_abs_mean=0.062123, token_max_abs_max=0.062500
- `dance_in_da_party_001__A464` @ init_log_index `0`: token_mae_mean=0.233440, token_max_abs_mean=0.713028, token_max_abs_max=1.437500
- `dance_in_da_party_001__A464` @ init_log_index `1583`: token_mae_mean=0.234277, token_max_abs_mean=0.713154, token_max_abs_max=1.437500

## Token Summary
- token_mae: mean=0.000000, std=0.000000, max=0.000000, p95=0.000000
- token_rmse: mean=0.000000, std=0.000000, max=0.000000, p95=0.000000
- token_max_abs: mean=0.000000, std=0.000000, max=0.000000, p95=0.000000

## End-to-End Summary
- action_mae: mean=0.000000, std=0.000000, max=0.000001, p95=0.000001
- action_rmse: mean=0.000000, std=0.000000, max=0.000001, p95=0.000001
- action_max_abs: mean=0.000001, std=0.000001, max=0.000004, p95=0.000002
- qtarget_mae: mean=0.000000, std=0.000000, max=0.000000, p95=0.000000
- qtarget_rmse: mean=0.000000, std=0.000000, max=0.000000, p95=0.000000
- qtarget_max_abs: mean=0.000001, std=0.000000, max=0.000002, p95=0.000001
