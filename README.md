# Artery: Fast inference engine written in Blood (built on TensorFold)

## Summary

Artery is a prototype for measuring **Blood versus Zig performance in a working AI inference engine** setting. It runs one model, Qwen4-35B-A3B, on Metal. The reference is [TensorFold](https://github.com/ashhart/TensorFold), built from unmodified Zig source. The purpose is **not** to provide a competing implementation, but to explore the limits of what Blood can potentially do for inference and local AI.

**TLDR;:** Blood is not faster than Zig for AI inference when using the same inference methodology (TensorFold), model, and kernels. Performance on pre-fill and decode is on-par, which is well done for a completely new language at the time of writing (29 Dec 2026).

## Run it yourself

Clone the repo and run:

```sh
./control/benchmark.sh
```

**Before you start:** use an Apple Silicon Mac, Python 3.9 or newer, and full Xcode with the Metal toolchain. If Metal is missing, run `xcodebuild -downloadComponent MetalToolchain`. Allow approx. **60 GB of free disk**. We tested on a 128 GB M5 Max -- the minimum usable memory has not been established.

The script fetches pinned tools and model files as needed, verifies their checksums, builds the benchmark, and runs **12 trials**: prose and code at 32K, 64K and 128K, with the drafter on. It reuses a complete Hugging Face cache when available. No package manager, Python packages or API keys are required. Allow ~2½ hrs for the timed trials on an M5 Max. Plug the Mac into power.

```sh
python3 bench/control_report.py
```

The second command shows progress without launching either model. Rerunning the first command skips completed trials if the inputs and binaries still match. If the Mac sleeps during a trial, the runner flags it for a retry. Use a new directory to start over.

## Measurements

Configuration: Apple M5 Max · 128 GB unified memory · macOS 27.0.1 · Xcode 27.3 · Blood 0.0.25 · Zig 0.17.0. Rates are **tokens per second**. Each ratio is Blood divided by Zig, computed before rounding. Each cell is one run -- more turns will add to the precision.

Blood’s median difference from Zig was **+0.35% for prefill** and **−0.08% for decode**. Both hosts used the same TensorFold Metal kernels.

### Drafter on — prefill

| Window | Input | Zig host | Blood host | Ratio |
|---:|:---|---:|---:|---:|
| 32K | Prose | 100.47 | 104.47 | 1.0399× |
| 32K | Code | 106.27 | 106.32 | 1.0004× |
| 64K | Prose | 107.93 | 108.65 | 1.0067× |
| 64K | Code | 106.67 | 104.45 | 0.9791× |
| 128K | Prose | 103.38 | 104.92 | 1.0149× |
| 128K | Code | 103.77 | 103.67 | 0.9990× |

### Drafter on — decode

| Window | Input | Zig host | Blood host | Ratio | Accepted / proposed, each |
|---:|:---|---:|---:|---:|---:|
| 32K | Prose | 32.75 | 36.07 | 1.1016× | 54/73 |
| 32K | Code | 42.16 | 41.25 | 0.9784× | 63/63 |
| 64K | Prose | 35.64 | 35.40 | 0.9932× | 52/74 |
| 64K | Code | 41.14 | 40.34 | 0.9806× | 63/63 |
| 128K | Prose | 34.35 | 35.32 | 1.0281× | 52/74 |
| 128K | Code | 34.71 | 34.89 | 1.0052× | 51/75 |

Both hosts generated the same **768 output token IDs** across the six pairs and accepted **335 of 422 proposals** each. The recorded Metal dispatch fingerprints matched for every pair.

# How the comparison works

- **Same weights and inputs.** Both hosts load [Qwen4-35B-A3B-TFQ-Ultra-4.50bpw](https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/tree/ecc9af014a43f7fe9d2774f008dae816544dfce4). Artery tokenizes each prompt once for both hosts. Prose comes from *War and Peace*. Code comes from the pinned [TensorFold source](https://github.com/ashhart/TensorFold/tree/ea4b16a53f07c0dd73359d3e87319e9beb49281e). The benchmark checks prompt hashes against the published records.
- **Full windows.** K means 1,024 tokens. Each window holds the prompt plus exactly 128 generated tokens. At 128K that is 130,944 input tokens and 128 output tokens. Greedy sampling, seed 42, no early EOS, one lane, no prompt or reply reuse.
- **Cold prompt, warm server.** Each trial starts a fresh server, warms it with 2,064 input and 8 output tokens, then sends the timed request. Only one server runs at a time. The MTP (multi-token prediction) head proposes one token per eligible step. TensorFold’s copied continuations are capped at zero with `TF_X3_COPY_CAP=0`.
- **Server timers.** Prefill is prompt tokens divided by seconds through the first generated token. Decode is the remaining 127 tokens divided by decode seconds. These are not end-to-end rates: model loading, prompt tokenization and HTTP transport are excluded.
- **Scope.** The unmodified TensorFold server checks correctness before timing. The timed runs switch between [Blood](control/host.blood) and [Zig](control/bridge.zig) in one TensorFold executable for graph traversal, prompt chunk boundaries, draft acceptance and recurrent state selection. The server, operators and Metal kernels are shared. Identical sampled tokens do not prove identical logits or general model quality. These trials did not run quality evaluations.

### Evidence

Refer [Draft-on observations](results/control/m5-max/mtp-32-128.json), which shows runs from 32K, 64K, and 128K context size. More receipts are welcome.

The [Blood engine](src/), [Metal kernels and native bridge](native/), [benchmark harness](bench/control.py) and [build scripts](tools/) are included. `make test` runs the Blood checks and Python tests. `make integration MODEL=/path/to/snapshot` exercises a real local Artery server.

## Credits
Artery is built on Ash Hart's TensorFold inference engine. It is not meant as a competitor, merely an experiment. See [CREDITS.md] for details. If we accidentally left anyone out of the CREDITS.md, we apologise in advance.

## License
Artery is licensed under Apache-2.0, similar to TensorFold.
