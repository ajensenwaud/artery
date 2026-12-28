# Artery: Fast inference engine written in Blood (using TensorFold as the starting point)

Artery is a prototype for measuring **Blood versus Zig in a working AI inference engine**. It runs one model, Qwen4-35B-A3B, on Metal. The reference is [Ash Hart’s TensorFold](https://github.com/ashhart/TensorFold), built from unmodified Zig source. The purpose is **not** to provide a competing implementation, but to explore the limits of what Blood can potentially do for inference and local AI.

## Run it yourself

Clone the repo and run: 

```sh
./benchmark.sh
```

**Before you start:** use an Apple Silicon Mac, Python 3.9 or newer, and full Xcode with the Metal toolchain. If Metal is missing, run `xcodebuild -downloadComponent MetalToolchain`. Allow approx. **60 GB of free disk**. We tested on a 128 GB M5 Max -- the minimum usable memory has not been established. 

The script fetches pinned tools and model files as needed, verifies their checksums, builds both servers, and runs **16 trials**: prose and code at 32K, 64K, 128K and 256K, with the drafter on. It reuses a complete Hugging Face cache when available. No package manager, Python packages or API keys are required. Allow ~3-4 hrs for the complete benchmark depending on your M5.  

For a shorter run, choose one command instead:

```sh
./benchmark.sh --smoke             # 4K prose on both servers; same download, short run
./benchmark.sh --windows 32        # 32K prose and code, about 18 minutes
./benchmark.sh --windows 64 128    # just 64K and 128K
./benchmark.sh --plain             # separate 32K comparison, drafter off
```

The second command shows progress without launching either model. Rerunning the first command skips completed trials if the inputs and binaries still match. If the Mac sleeps during a trial, the runner flags it for a retry. Use a new directory to start over.

## Measurements

Configuration: Apple M5 Max · 128 GB unified memory · macOS 27.0.1 · Xcode 27.3 · Blood 0.0.25 · Zig 0.17.0. Rates are **tokens per second**. Each ratio is Artery divided by TensorFold, computed before rounding. Each cell is one run -- more turns will add to the precision..

### Drafter on — prefill

| Window | Input | TensorFold (Zig) | Artery (Blood) | Ratio |
|---:|:---|---:|---:|---:|
| 32K | Prose | 105.40 | 163.46 | 1.55× |
| 32K | Code | 102.21 | 174.37 | 1.71× |
| 64K | Prose | 103.84 | 187.40 | 1.80× |
| 64K | Code | 102.86 | 180.22 | 1.75× |
| 128K | Prose | 104.69 | 180.45 | 1.72× |
| 128K | Code | 102.68 | 188.15 | 1.83× |
| 256K | Prose | 105.14 | 173.02 | 1.65× |
| 256K | Code | 102.50 | 183.93 | 1.79× |

### Drafter on — decode

| Window | Input | TensorFold (Zig) | Artery (Blood) | Ratio | Accepted / proposed, each |
|---:|:---|---:|---:|---:|---:|
| 32K | Prose | 35.18 | 57.84 | 1.64× | 54/73 |
| 32K | Code | 39.60 | 70.10 | 1.77× | 63/63 |
| 64K | Prose | 34.87 | 59.74 | 1.71× | 52/74 |
| 64K | Code | 39.81 | 68.51 | 1.72× | 63/63 |
| 128K | Prose | 34.47 | 55.39 | 1.61× | 52/74 |
| 128K | Code | 33.58 | 56.61 | 1.69× | 51/75 |
| 256K | Prose | 30.85 | 36.78 | 1.19× | 42/85 |
| 256K | Code | 36.58 | 46.64 | 1.28× | 56/70 |

Both servers generated the same **1,024 output token IDs** across the eight pairs and accepted **433 of 577 proposals** each. Artery’s decode advantage narrowed at 256K, which need s to be investigated. 

# How the comparison works

- **Same weights and inputs.** Both native HTTP servers load [Qwen4-35B-A3B-TFQ-Ultra-4.50bpw](https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/tree/ecc9af014a43f7fe9d2774f008dae816544dfce4). Artery tokenizes each prompt once for both servers. Prose comes from *War and Peace*. Code comes from the pinned [TensorFold source](https://github.com/ashhart/TensorFold/tree/ea4b16a53f07c0dd73359d3e87319e9beb49281e). The benchmark checks prompt hashes against the published records.
- **Full windows.** K means 1,024 tokens. Each window holds the prompt plus exactly 128 generated tokens. At 256K that is 262,016 input tokens and 128 output tokens. Greedy sampling, seed 42, no early EOS, one lane, no prompt or reply reuse.
- **Cold prompt, warm server.** Each trial starts a fresh server, warms it with 2,064 input and 8 output tokens, then sends the timed request. Only one server runs at a time. The MTP (multi-token prediction) head proposes one token per eligible step. TensorFold’s copied continuations are capped at zero with `TF_X3_COPY_CAP=0`.
- **Server timers.** Prefill is prompt tokens divided by seconds through the first generated token. Decode is the remaining 127 tokens divided by decode seconds. These are not end-to-end rates: model loading, prompt tokenization and HTTP transport are excluded.
- **Scope.** Artery uses Blood for the engine, Objective-C for the Metal and regex bridge, and its own Metal kernels. TensorFold uses its native Zig and Metal paths. Differences in kernels, scheduling, compiler settings and machine state can affect the result. Identical sampled tokens do not prove identical logits or general model quality. These trials did not run quality evaluations.

### Evidence 

[Draft-on observations](results/contexts/m5-max/mtp.json) · [Draft-off observations](results/contexts/m5-max/plain.json) · [64K sleep interruption and replacement](results/contexts/m5-max/sleep-replay.json)

The [Blood engine](src/), [Metal kernels and native bridge](native/), [benchmark harness](bench/contexts.py) and [build scripts](tools/) are included. `make test` runs the Blood checks and Python tests. `make integration MODEL=/path/to/snapshot` exercises a real local Artery server.

## Credits
Artery is built on Ash Hart's TensorFold inference engine. It is not meant as a competitor, merely an experiment. See [CREDITS.md] for details. If we accidentally left anyone out of the CREDITS.md, we apologise in advance.

## License
Artery is licensed under Apache-2.0, similar to TensorFold.

