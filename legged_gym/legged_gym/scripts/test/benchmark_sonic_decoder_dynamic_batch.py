#!/usr/bin/env python3
"""Microbenchmark original vs dynamic-batch Sonic decoder ONNX."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

LOCAL_SONIC_RELEASE = Path(__file__).resolve().parents[3] / "resources" / "sonic" / "policy" / "release"

DEFAULT_ORIGINAL_MODEL = str(LOCAL_SONIC_RELEASE / "model_decoder.onnx")
DEFAULT_DYNAMIC_MODEL = str(LOCAL_SONIC_RELEASE / "model_decoder_dynamic_batch.onnx")
DEFAULT_OUTPUT = (
    "/home/xcp/workspace/PhysHSI-main/"
    "legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_benchmark.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark original vs dynamic-batch Sonic decoder.")
    parser.add_argument("--original-model", default=DEFAULT_ORIGINAL_MODEL)
    parser.add_argument("--dynamic-model", default=DEFAULT_DYNAMIC_MODEL)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--obs-dim", type=int, default=994)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64, 128, 256, 512],
        help="Batch sizes for the dynamic model.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-csv", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def bench(fn, repeats):
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vals.append(time.perf_counter() - t0)
    vals = np.asarray(vals, dtype=np.float64)
    return float(vals.mean()), float(vals.std())


def main():
    args = parse_args()

    rng = np.random.default_rng(args.seed)
    obs = rng.standard_normal((args.num_samples, args.obs_dim), dtype=np.float32)

    orig = ort.InferenceSession(args.original_model, providers=[args.provider])
    dyn = ort.InferenceSession(args.dynamic_model, providers=[args.provider])
    input_name_orig = orig.get_inputs()[0].name
    input_name_dyn = dyn.get_inputs()[0].name

    # Warmup
    for _ in range(20):
        orig.run(None, {input_name_orig: obs[:1]})
        dyn.run(None, {input_name_dyn: obs[:1]})
        dyn.run(None, {input_name_dyn: obs[: min(64, args.num_samples)]})

    rows = []

    def run_orig():
        for i in range(args.num_samples):
            orig.run(None, {input_name_orig: obs[i : i + 1]})

    mean_s, std_s = bench(run_orig, args.repeats)
    rows.append(
        {
            "mode": "original",
            "batch_size": 1,
            "num_samples": args.num_samples,
            "mean_seconds": mean_s,
            "std_seconds": std_s,
            "samples_per_second": args.num_samples / mean_s,
        }
    )

    for bs in args.batch_sizes:
        def run_dyn(bs=bs):
            for i in range(0, args.num_samples, bs):
                dyn.run(None, {input_name_dyn: obs[i : i + bs]})

        mean_s, std_s = bench(run_dyn, args.repeats)
        rows.append(
            {
                "mode": "dynamic",
                "batch_size": bs,
                "num_samples": args.num_samples,
                "mean_seconds": mean_s,
                "std_seconds": std_s,
                "samples_per_second": args.num_samples / mean_s,
            }
        )

    save_csv = Path(args.save_csv)
    save_csv.parent.mkdir(parents=True, exist_ok=True)
    with save_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "mode",
                "batch_size",
                "num_samples",
                "mean_seconds",
                "std_seconds",
                "samples_per_second",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved benchmark to: {save_csv}")
    for row in rows:
        print(
            f"{row['mode']:>8} batch={int(row['batch_size']):>3d} "
            f"mean={row['mean_seconds']:.6f}s std={row['std_seconds']:.6f}s "
            f"throughput={row['samples_per_second']:.1f} samples/s"
        )


if __name__ == "__main__":
    main()
