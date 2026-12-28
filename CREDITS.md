# Credits

## TensorFold - the reference inference implementation

**[Ash Hart](https://github.com/ashhart) created [TensorFold](https://github.com/ashhart/TensorFold).** TensorFold is the reference implementation for Artery’s Qwen4 port and the Zig engine measured in the benchmark. Thank you to Ash and the TensorFold contributors for making the engine, model packaging and implementation details available.

Artery is a separate prototype. Its Blood engine, Objective-C bridge and Metal kernels are not the upstream TensorFold release. The benchmark builds [TensorFold at `ea4b16a5`](https://github.com/ashhart/TensorFold/tree/ea4b16a53f07c0dd73359d3e87319e9beb49281e) without source changes. It also uses excerpts from that checkout as code prompts. The results and their interpretation are Artery’s, not an endorsement by TensorFold.

Copyright 2026 TensorFold contributors. See the retained [NOTICE](licenses/TensorFold/NOTICE), [Apache License 2.0](licenses/TensorFold/LICENSE), [earlier MIT notice](licenses/TensorFold/MIT.txt) and [upstream third-party notices](https://github.com/ashhart/TensorFold/blob/ea4b16a53f07c0dd73359d3e87319e9beb49281e/THIRD_PARTY_NOTICES.md).

## Model and tokenizer

- The [Qwen team](https://huggingface.co/Qwen) published [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and its tokenizer.
- TensorFold published the [quantized checkpoint](https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/tree/ecc9af014a43f7fe9d2774f008dae816544dfce4) and packaged the native server’s tokenizer assets. The benchmark downloads the model’s [license](https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw/blob/ecc9af014a43f7fe9d2774f008dae816544dfce4/LICENSE) and preserves the tokenizer license and provenance. No weights are included in this repository.

## Text and tools

- Leo Tolstoy, *War and Peace*, translated by Louise and Aylmer Maude. Prose prompts use [Project Gutenberg eBook #2600](https://www.gutenberg.org/ebooks/2600). The runner downloads the text separately. See [Project Gutenberg’s terms](https://www.gutenberg.org/policy/license.html) and check local copyright rules.
- [Blood](https://blood-lang.org/) by [Anomaly and contributors](https://github.com/anomalyco/blood), the [Zig project](https://ziglang.org/), [Apple Metal](https://developer.apple.com/metal/) and [Python](https://www.python.org/) provide the compilers, GPU runtime and benchmark tooling.
