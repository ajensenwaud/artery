# Artery: Blood vs Zig on TensorFold’s Metal backend

Artery is a prototype that tests whether switching inference scheduling from Zig to Blood changes the speed of Qwen4-35B-A3B on Apple Silicon. Both hosts use the same TensorFold Metal kernels.

**Neither host was consistently faster.** Across six paired workloads, Blood’s median throughput relative to Zig was **0.35% higher for prefill** and **0.08% lower for decode**. We ran each host once per workload, so these measurements can’t establish a language-level speed advantage.

## Run it yourself

From the repository root on a Mac plugged into power, run:

```sh
./control/benchmark.sh --wait-ac
```

You’ll need Apple Silicon, Python 3.9 or newer, full Xcode with the Metal toolchain, and about 60 GB of free disk space. If Metal is missing, run `xcodebuild -downloadComponent MetalToolchain`.

The script downloads and verifies the pinned tools and model, builds the benchmark and checks both hosts against TensorFold before timing them. The 12 timed trials took about 2½ hours on our 128 GB M5 Max, excluding setup. Rerun the command to resume. Use `python3 bench/control_report.py` to inspect completed pairs.

## Results

Apple M5 Max · 128 GB unified memory · macOS 27.0.1 · Xcode 27.3 · Blood 0.0.25 · Zig 0.17.0

Rates are **tokens per second** with the MTP drafter on. Each Δ is `(Blood / Zig − 1) × 100%`, calculated before rounding. The headline figures are the medians of the six differences in each column.

| Window | Input | Zig prefill | Blood prefill | Prefill Δ | Zig decode | Blood decode | Decode Δ |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 32K | Prose | 100.47 | 104.47 | +3.99% | 32.75 | 36.07 | +10.16% |
| 32K | Code | 106.27 | 106.32 | +0.04% | 42.16 | 41.25 | −2.16% |
| 64K | Prose | 107.93 | 108.65 | +0.67% | 35.64 | 35.40 | −0.68% |
| 64K | Code | 106.67 | 104.45 | −2.09% | 41.14 | 40.34 | −1.94% |
| 128K | Prose | 103.38 | 104.92 | +1.49% | 34.35 | 35.32 | +2.81% |
| 128K | Code | 103.77 | 103.67 | −0.10% | 34.71 | 34.89 | +0.52% |

All six pairs matched on recorded Metal dispatch fingerprints, output token IDs and draft acceptance counts. Neither host reused cached prompt tokens.

[Raw measurements and verification records](results/control/m5-max/mtp-32-128.json) · [Benchmark script](bench/control.py)

## What changed between runs

One instrumented [TensorFold](https://github.com/ashhart/TensorFold/tree/ea4b16a53f07c0dd73359d3e87319e9beb49281e) executable switches between [Blood](control/host.blood) and [Zig](control/bridge.zig) for graph traversal, prompt chunk boundaries, draft acceptance and recurrent state selection. Both use the same server, caches, operator interface and unmodified Metal kernels. The rates measure inference with each scheduler, not time spent in the scheduler alone.

- **Inputs:** Both hosts use the same [Qwen4-35B-A3B checkpoint](https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/tree/ecc9af014a43f7fe9d2774f008dae816544dfce4) and prompt tokens from *War and Peace* or TensorFold source code. Each window includes 128 generated tokens. K means 1,024 tokens.
- **Warm-up:** Each trial starts a fresh server, processes 2,064 input tokens and generates 8 tokens before the timed request. Only one server runs at a time.
- **Timing:** Prefill is the prompt token count divided by the time to the first generated token. Decode is 127 divided by the seconds spent generating the remaining 127 tokens. Both exclude model loading, tokenization and HTTP transport.

## Credits

Artery builds on [TensorFold](https://github.com/ashhart/TensorFold), created by Ash Hart. See [CREDITS.md](CREDITS.md) for contributors, sources and licenses.

## License

[Apache 2.0](LICENSE)
