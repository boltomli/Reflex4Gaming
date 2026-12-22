# NOTICE

This repository contains original code (scripts/, native/cpp_vision_serve.cpp, docs/) and
depends on third-party software that is downloaded at setup time rather than vendored:

- **APUS-Reflex4** model, runtime and GGUF export — (c) APUS AI Lab, licensed under the
  Apache License 2.0. Source: https://huggingface.co/apus-ailab/APUS-Reflex4-GGUF-Q4_K_M
  (weights: https://huggingface.co/apus-ailab/APUS-Reflex4-10M).
  The downloaded snapshot keeps its own LICENSE, SHA256SUMS and runtime/LICENSE-ms-swift.
- **llama.cpp** (ggml-org), pinned at commit ca717f3052fc52acb9c0849df901ced6dab34150 —
  MIT License. https://github.com/ggml-org/llama.cpp
- **Python packages** installed into .build/venv: torch (BSD-3-Clause), transformers
  (Apache-2.0), safetensors (Apache-2.0), numpy (BSD-3-Clause), sentencepiece (Apache-2.0),
  pillow (MIT-CMU). Their licenses apply to the installed packages.

`native/cpp_vision_serve.cpp` is a derivative of `runtime/cpp_hidden.cpp` from the
APUS-Reflex4 GGUF snapshot (Apache-2.0) and is distributed under the same license; see
the repository root `LICENSE`.

No model weights, official runtime files or llama.cpp sources are stored in this git
repository; they are fetched by `scripts/setup.ps1` into `apus-reflex4/` and
`.build/`, both ignored by git.
