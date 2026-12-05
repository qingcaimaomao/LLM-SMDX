<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <img src="assets/icon-mark.png" width="220" alt="LLM-SMDX mark">
</p>

<p align="center">
  <i>This chicken tried to run the chicken-401B model inside its own brain and got cooked 🍗</i><br>
  <b>Compute specs:</b><br>
  Brain processor: chicken-KFC10<br>
  Brain clock: 5.0GHz rice-eating frequency<br>
  Memory: 200g chicken brain capacity<br>
  Cooling: natural air cooling<br>
  <b>Failure reason:</b> the 401B model was too large, the brain overloaded, thermal runaway followed, and it ended up as a delicious KFC Original Recipe chicken.
</p>

[![sh](https://img.shields.io/badge/sh-4EAA25?style=flat-square&logo=gnubash&logoColor=white)](https://www.gnu.org/software/bash/)
[![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![C](https://img.shields.io/badge/C-A8B9CC?style=flat-square&logo=c&logoColor=white)](https://en.cppreference.com/w/c)
[![GLSL](https://img.shields.io/badge/GLSL-5586A4?style=flat-square&logo=opengl&logoColor=white)](https://www.khronos.org/opengl/wiki/OpenGL_Shading_Language)
[![Vulkan](https://img.shields.io/badge/Vulkan-AC162C?style=flat-square&logo=vulkan&logoColor=white)](https://www.khronos.org/vulkan/)
[![GCC](https://img.shields.io/badge/GCC-388D3F?style=for-the-badge&logo=gnu&logoColor=white)](https://gcc.gnu.org/)
[![Clang](https://img.shields.io/badge/Clang-262D3A?style=for-the-badge&logo=llvm&logoColor=white)](https://clang.llvm.org/)
[![Android](https://img.shields.io/badge/Android-34A853?style=for-the-badge&logo=android&logoColor=white)](https://www.android.com/)
[![Termux](https://img.shields.io/badge/Termux-000000?style=for-the-badge&logo=terminal&logoColor=white)](https://termux.com/)
[![GGUF](https://img.shields.io/badge/GGUF-gray?style=for-the-badge)](https://github.com/ggerganov/ggml)

<p align="center">
  A GGUF / .mtmd inference runtime written in C<br>
  CPU by default<br>
  OpenGL, Vulkan 1.1, OpenGL ES and CUDA as optional backends
</p>

English documentation is this file / Chinese [README.md](README.md)

## Overview

LLM-SMDX is an engineering-oriented local inference runtime
No Python
No PyTorch
Builds into several command-line tools
Supports GGUF and .mtmd containers
Includes a BPE tokenizer
Includes KV cache
Includes quantized weights
Includes an OpenAI-compatible HTTP interface
Includes a multimodal image input path
Supports a Vulkan 1.1 compute shader backend

## Highlights

- Lightweight
- Low disk usage
- The nine CPU binaries take only about 2.6MB, excluding model files
- No Python or PyTorch runtime dependencies
- CPU backend by default
- Optional Vulkan 1.1 compute shader backend

## Getting the source

```sh
git clone https://github.com/qingcaimaomao/LLM-SMDX.git
cd LLM-SMDX
```

## Build

Requires a C compiler and sh
Supports GCC and Clang
The build script does not install dependencies automatically

```sh
./build.sh
```

Parallel compilation is enabled by default
Set `JOBS=2` in memory-constrained environments
Set `JOBS=8` on multi-core machines
Enable the GPU backend

```sh
./build.sh -gpu
```

The GPU backend menu includes
OpenGL
Vulkan 1.1
OpenGL ES
CUDA
All backends

The Vulkan backend uses Vulkan 1.1 compute shaders

## Run

Interactive CLI

```sh
./build/llm-smdx-cli -m model.gguf -ctx 2048            # KV defaults to f32; -kv f16 halves memory
```

Single completion

```sh
./build/llm-smdx-completion -m model.gguf -p "Hello" -n 64
```

HTTP service

```sh
./build/llm-smdx-http -m model.gguf -port 10250 -ctx 2048 -kv f32   # server KV defaults to f16; keep the default if memory is tight
```

Multimodal input

```sh
./build/llm-smdx-mm model.gguf image.png
```

## Build artifacts

- `build/llm-smdx-cli`
- `build/llm-smdx-http`
- `build/llm-smdx-completion`
- `build/llm-smdx-mtmd`
- `build/llm-smdx-gguf-mtmd`
- `build/llm-smdx-weight`
- `build/llm-smdx-gpu`
- `build/llm-smdx-npu`
- `build/llm-smdx-mm`
- `build/lib/libllm-smdx_gpu_*.so`

All build artifacts use lowercase names

## Benchmarks

Test conditions
- Model: Qwen2.5-0.5B-Instruct Q4_K_M
- KV cache: f32 (default)
- Context: 512
- Temperature: 0

Phone, ARM64, 8-core homogeneous A53/A55, P60 processor, no dotprod, no i8mm
- 30.7 tok/s peak, -Rr 4bit -Rrffn 4bit
- 23.7 tok/s with only -Rr 4bit, 4bit record
- 13.52 tok/s best run with -Rr 4bit; other runs ranged from 12.35 to 13.62
- llama.cpp -t 4, Prompt 23.8 to 26.0 t/s, Gen 12.3 to 12.6 tok/s

- x86_64 cloud host, clang SMDX / 64.37 to 70.29 tok/s
- x86_64 gcc SMDX / 69.95 to 69.86 tok/s
- x86_64 llama.cpp / 70.40 tok/s

## DX quantization data
- GGUF Q4_K_M / size 397.8MB / 70.29 tok
- dx4_2 / size 290.2MB / 11.88 tok
- dx4_4 / size 319.1MB / 12.37 tok
<p align="center">
  <img src="assets/icon-dx.png" width="180" alt="LLM-SMDX dx">
</p>
## Build options

```sh
JOBS=4 ./build.sh            # default portable build: -O3 -mtune=native, runtime AVX2 dispatch on x86
MT_NATIVE=1 ./build.sh       # adds -march=native, runs only on this machine
MT_WARN=1 ./build.sh         # print full compiler warnings (only a count by default)
MT_BIND=1 ./build.sh         # pin threads across cores by core index at runtime
```

## Directory layout

- `src` C source
- `shaders` Vulkan compute shaders
- `prebuilt` precompiled GPU libraries
- `build.sh` build script

## Security

`llm-smdx-http` listens on `127.0.0.1` by default
Use `-host <addr>` to change the bind address
Optional built-in Bearer authentication: `-key <token>` or the `MT_HTTP_KEY` environment variable
It refuses to start when bound to a non-loopback address without a key
For public deployments, still put it behind a reverse proxy and TLS

## Contact

- Email 3946205863@qq.com
- QQ 3946205863

## License

See `LICENSE` for the project license
See `NOTICE.txt` for third-party notices
IQ quantization references retain the relevant llama.cpp notices

> （注：部分内容由豆包 AI 生成）