<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <img src="assets/icon-mark.png" width="220" alt="LLM-SMDX mark">
</p>
<p align="center">
  <i>This chicken tried to run the chicken-401B model in its own brain, and ended up cooked. 🍗</i><br>
  <b>Specs:</b><br>
  Brain Processor: chicken-KFC10<br>
  Clock Speed: 5.0GHz (Pecking rate)<br>
  Memory: 200g chicken brain capacity<br>
  Cooling: Natural air cooling<br>
  <b>Failure Reason:</b> Due to the massive parameter count of the 401B model, the brain's compute power overloaded, causing a thermal runaway. It eventually turned into a delicious KFC Original Recipe Chicken.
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
  A C implementation of a GGUF / .mtmd inference runtime<br>
  CPU is the default backend<br>
  OpenGL Vulkan 1.1 OpenGL ES CUDA are optional backends
</p>

English documentation is this file/中文 [README-cn.md](README-cn.md)

## Overview

LLM-SMDX is an engineering-oriented local inference runtime
No Python dependency
No PyTorch dependency
The build produces command-line tools
GGUF and .mtmd containers are supported
BPE tokenizer
KV cache
Quantized weights
OpenAI-compatible HTTP endpoint
Multimodal image input path
Vulkan 1.1 compute shader backend

This release is a technical preview
Not a production inference service

## Advantages

- Lightweight
- Low disk usage
- CPU build executables use only about 2.6MB excluding model files
- No Python or PyTorch runtime dependency
- CPU backend by default
- Optional Vulkan 1.1 compute shader backend

## Clone

```sh
git clone https://github.com/qingcaimaomao/LLM-SMDX.git
cd LLM-SMDX
```

## Build

A C compiler and sh are required
GCC and Clang are supported
The build script does not install dependencies

```sh
./build.sh
```

Parallel build is enabled by default
Use `JOBS=2` on memory-constrained systems
Use `JOBS=8` on many-core systems
Enable GPU backends

```sh
./build.sh -gpu
```

GPU backend menu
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

One-shot completion

```sh
./build/llm-smdx-completion -m model.gguf -p "Hello" -n 64
```

HTTP server

```sh
./build/llm-smdx-http -m model.gguf -port 10250 -ctx 2048 -kv f32   # server KV defaults to f16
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

## Measured performance

Test setup
- Model Qwen2.5-0.5B-Instruct Q4_K_M
- KV cache f32 (default)
- Context 512
- Temperature 0

Phone ARM64, 8 identical A53/A55 cores, P60 SoC, no dotprod, no i8mm
- 30.7 tok/s best case, -Rr 4bit -Rrffn 4bit
- 23.7 tok/s, only -Rr 4bit
- 13.52 tok/s, the best -Rr 4bit run, other runs land in 12.2 to 13.52
- llama.cpp -t 4, Prompt 23.8 to 26.0 t/s, Gen 12.3 to 12.6 tok/s

- x86_64 cloud host / AMD EPYC 9Y24 / 2 vCPU / 4GB RAM / no GPU / 66.4 to 68.4 tok/s (portable build, runtime AVX2 dispatch)
- x86_64 llama.cpp 34.4 to 47.2

## Build options

```sh
JOBS=4 ./build.sh            # portable default: -O3 -mtune=native, runtime AVX2 dispatch
MT_NATIVE=1 ./build.sh       # add -march=native, host-only binary
MT_WARN=1 ./build.sh         # print compiler warnings (default is a count only)
MT_BIND=1 ./build.sh         # spread worker threads across cores by index
```

On x86_64 the quantized dot products (Q4_K / Q5_0 / Q6_K / Q4_0 / Q5_0 / Q8_0) and the f32 dot
product pick AVX2 at runtime and fall back to scalar kernels when it is unavailable, so one
binary runs on old CPUs. ARM uses NEON.

## Layout

- `src` C sources
- `shaders` Vulkan compute shaders
- `prebuilt` prebuilt GPU libraries
- `build.sh` build script

## Security

`llm-smdx-http` listens on `127.0.0.1` by default
Use `-host <addr>` to change the bind address
Optional Bearer authentication: `-key <token>` or `MT_HTTP_KEY`
Refuses to start on a non-loopback address without a key
Public deployment should still use a reverse proxy with TLS

## Contact

- Email 3946205863@qq.com
- QQ 3946205863

## License

See `LICENSE`
Third-party notices are in `NOTICE.txt`
IQ quantization references llama.cpp and its notices are retained
