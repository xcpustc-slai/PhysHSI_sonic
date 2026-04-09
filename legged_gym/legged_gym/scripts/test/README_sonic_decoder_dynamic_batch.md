# Sonic Decoder Dynamic-Batch Validation

## Purpose

This experiment checks whether we can rewrite the Sonic decoder ONNX model from a
fixed batch-1 interface:

- input: `obs_dict [1, 994]`
- output: `action [1, 29]`

to a dynamic-batch interface:

- input: `obs_dict [batch, 994]`
- output: `action [batch, 29]`

without changing the decoder's numerical behavior.

This matters because the current `carrybox + sonic` training path calls the
decoder once per environment. With many environments, that creates a large
throughput bottleneck. A dynamic-batch decoder is a prerequisite for true
batched inference.

## What Was Changed

We do not overwrite the original Sonic model.

Instead, we create a separate copy:

- original: `/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_decoder.onnx`
- dynamic copy: [model_decoder_dynamic_batch.onnx](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/model_decoder_dynamic_batch.onnx)

The only graph edit is:

- first input dimension: `1 -> batch`
- first output dimension: `1 -> batch`

No weights, node parameters, or layer topology are changed.

## Validation Logic

We validate the rewritten model in two ways using real Sonic logs from:

- `/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run`

### 1. Batch-1 Equivalence

For each real decoder input sample:

- run original decoder on shape `(1, 994)`
- run dynamic decoder on shape `(1, 994)`
- compare the two `action (1, 29)` outputs

If the outputs match, the graph rewrite did not change single-sample behavior.

### 2. Batch-N Equivalence

Take the same real inputs and group them into batches, for example `(128, 994)`.

- run original decoder sample-by-sample
- run dynamic decoder once per batch
- compare each row of batched output against the corresponding original sample

If the outputs match, the dynamic-batch model is behaving like the original
decoder, just with a wider batch dimension.

## Scripts

### Create the dynamic-batch ONNX copy

[make_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/make_sonic_decoder_dynamic_batch.py)

Run:

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/make_sonic_decoder_dynamic_batch.py
```

### Validate the rewritten model

[validate_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/validate_sonic_decoder_dynamic_batch.py)

Run:

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/validate_sonic_decoder_dynamic_batch.py \
  --save-report /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_report.csv
```

## Result

Using 512 real decoder inputs from the Sonic log, we obtained:

### Batch-1 equivalence

- `action_mae`: mean `0.00000000`, max `0.00000000`
- `action_rmse`: mean `0.00000000`, max `0.00000000`
- `action_max_abs`: mean `0.00000000`, max `0.00000000`

### Batch-N equivalence

- `action_mae`: mean `0.00000000`, max `0.00000000`
- `action_rmse`: mean `0.00000000`, max `0.00000000`
- `action_max_abs`: mean `0.00000000`, max `0.00000000`

This is strong evidence that the dynamic-batch rewrite preserves decoder
behavior for the tested inputs.

## Performance Sanity Check

CPU-only microbenchmark on 512 samples:

- original fixed batch-1: about `710` samples/s
- dynamic batch-8: about `3345` samples/s
- dynamic batch-64: about `6167` samples/s
- dynamic batch-128: about `8187` samples/s
- dynamic batch-256: about `10214` samples/s
- dynamic batch-512: about `13855` samples/s

This does not fully solve training throughput by itself, but it confirms that
dynamic batching is worth pursuing.

## Important Caveat

This validation shows numerical equivalence of the decoder mapping:

- `obs_dict -> action`

It does not by itself guarantee that the full `carrybox + sonic` training stack
will behave well. Training quality still depends on:

- whether the upper-level token distribution is sensible
- whether the decoder is called at the correct control frequency
- whether CPU/GPU transfer overhead is reduced
- whether the overall observation and reward design are aligned with Sonic
