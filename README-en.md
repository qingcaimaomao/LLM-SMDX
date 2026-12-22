<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <img src="assets/icon-mark.png" width="220" alt="LLM-SMDX mark">
</p>

<p align="center">
  <i>This chicken tried to run the chicken-401B model inside its own brain, and ended up cooked 🍗</i><br>
  <b>Compute specs:</b><br>
  Brain processor: chicken-KFC10<br>
  Brain clock: rice-eating frequency 5.0GHz<br>
  Memory: 200g chicken brain capacity<br>
  Cooling: passive air cooling<br>
  <b>Failure reason:</b> the 401B model was too large for the brain's compute, triggering thermal runaway, and it finally became a delicious KFC Original Recipe chicken.
</p>

<p align="center">
  <a href="https://www.gnu.org/software/bash/"><img src="https://img.shields.io/badge/lang-sh-4EAA25?style=plastic&amp;logo=gnubash&amp;logoColor=white" alt="sh"></a>
  <a href="https://en.cppreference.com/w/c"><img src="https://img.shields.io/badge/lang-C-A8B9CC?style=plastic&amp;logo=c&amp;logoColor=white" alt="C"></a>
  <a href="https://github.com/ggerganov/ggml"><img src="https://img.shields.io/badge/fmt-GGUF-666666?style=plastic" alt="GGUF"></a>
  <a href="#"><img src="https://img.shields.io/badge/arch-x86__64-0071C5?style=plastic&amp;logo=intel&amp;logoColor=white" alt="x86_64"></a>
  <br>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/gpu-CUDA-76B900?style=plastic&amp;logo=nvidia&amp;logoColor=white" alt="CUDA"></a>
  <a href="https://www.khronos.org/opengl/wiki/OpenGL_Shading_Language"><img src="https://img.shields.io/badge/gfx-GLSL-5586A4?style=plastic&amp;logo=opengl&amp;logoColor=white" alt="GLSL"></a>
  <a href="https://www.khronos.org/vulkan/"><img src="https://img.shields.io/badge/api-Vulkan-AC162C?style=plastic&amp;logo=vulkan&amp;logoColor=white" alt="Vulkan"></a>
  <a href="https://www.kernel.org/"><img src="https://img.shields.io/badge/os-Linux-FCC624?style=plastic&amp;logo=linux&amp;logoColor=black" alt="Linux"></a>
  <br>
  <a href="https://gcc.gnu.org/"><img src="https://img.shields.io/badge/cc-GCC-388D3F?style=plastic&amp;logo=gnu&amp;logoColor=white" alt="GCC"></a>
  <a href="https://clang.llvm.org/"><img src="https://img.shields.io/badge/cc-Clang-262D3A?style=plastic&amp;logo=llvm&amp;logoColor=white" alt="Clang"></a>
  <a href="https://www.android.com/"><img src="https://img.shields.io/badge/os-Android-34A853?style=plastic&amp;logo=android&amp;logoColor=white" alt="Android"></a>
  <a href="https://termux.com/"><img src="https://img.shields.io/badge/env-Termux-000000?style=plastic&amp;logo=terminal&amp;logoColor=white" alt="Termux"></a>
</p>

<p align="center">
  A GGUF / .mtmd inference runtime written in C<br>
  CPU is the default backend<br>
  OpenGL, Vulkan 1.1, OpenGL ES, and CUDA are optional backends
</p>

Chinese documentation: [README.md](README.md) / English documentation: this file

## Overview

LLM-SMDX is an engineering-oriented local inference runtime.
No Python dependency.
No PyTorch dependency.
It compiles into a set of command-line tools.
Supports GGUF and .mtmd.
Includes a BPE tokenizer.
Includes a KV cache.
Includes quantized weights.
Includes an OpenAI-compatible HTTP API.
Includes a multimodal image input path.
Supports the Vulkan 1.1 backend.

## Advantages

- Lightweight
- Low disk usage
- The nine CPU executables take only about 2.6MB, excluding model files
- No Python or PyTorch runtime dependency
- CPU backend by default
- Optional Vulkan 1.1 compute shader backend

## Getting the source

```sh
git clone https://github.com/qingcaimaomao/LLM-SMDX.git
cd LLM-SMDX
```

## Build
GCC and Clang are supported.
```sh
./build.sh
```
For memory-constrained environments, set `JOBS=2`.
For multi-core environments, set `JOBS=8`.
Enable the GPU backend:
```sh
./build.sh -gpu
```
GPU backends:
OpenGL
Vulkan 1.1
OpenGL ES
CUDA
The Vulkan backend uses Vulkan 1.1.

## Run

Interactive CLI:
```sh
./build/llm-smdx-cli -m model.gguf -ctx 2048            # KV defaults to f32; -kv f16 halves memory
```

Single continuation:
```sh
./build/llm-smdx-completion -m model.gguf -p "你好" -n 64
```

HTTP server:
```sh
./build/llm-smdx-http -m model.gguf -port 10250 -ctx 2048 -kv f32   # Server KV defaults to f16; keep the default if memory is tight
```

Multimodal input:
```sh
./build/llm-smdx-mm model.gguf image.png
```

The interactive CLI accepts picture markers directly, with or without a question. With no question, only the image is sent, without extra text:
```sh
>>> [picture:/path/to.jpg] what is this
>>> [picture:/path/to.jpg]
```
Prints `<不支持图片输入>` when the model has no vision tower (mmproj).

## Build outputs
- `build/llm-smdx-cli`
- `build/llm-smdx-ccr`
- `build/llm-smdx-http`
- `build/llm-smdx-completion`
- `build/llm-smdx-mtmd`
- `build/llm-smdx-weight`
- `build/llm-smdx-gpu`
- `build/llm-smdx-npu`
- `build/llm-smdx-mm`
- `build/lib/libllm-smdx_gpu_*.so`

## Measured results

Test conditions:
- Model: Qwen2.5-0.5B-Instruct Q4_K_M
- KV cache: f32 (default)
- Context: 512
- Temperature: 0

Mobile ARM64, 8-core homogeneous A53/A55, P60 processor, no dotprod, no i8mm:
- 30.7 tok/s peak, with `-Rr 4bit -Rrffn 4bit`
- 23.7 tok/s with only `-Rr 4bit` enabled; 4-bit record
- 19.76 tok/s; other runs fell between 17 and 19
- llama.cpp `-t 4`: Prompt 23.8 to 26.0 t/s, Gen 12.3 to 12.6 tok/s

x86 / AMD EPYC 9K65 192 / 4 cores / 8 GB RAM
## Concurrency 64
- x86_64 cloud host, clang, SMDX: 199.6 tok/s
- x86_64 vLLM-CPU: 173.6 tok/s

## DX quantization data
## Machine 1
- Server: x86 / Xeon Platinum 8582C / 2vCPU / 4G RAM
- Q4KM: 45.0 tok/s
- dx4_2: 63.3 tok/s
- Output: normal; no major difference between dx4_2 and regular Q4KM
- Model: qwen-q4km
## Machine 2
- Server: x86 / Xeon Platinum 8457C / 2vCPU / 4G RAM
- dx4_2 disk file size: 276.8 MB
- Q4KM disk file size: 379.4 MB
- dx4_2 result: 27.96 tok/s
- Q4KM result: 24.89 tok/s
- Output: normal; no major difference between dx4_2 and regular Q4KM
- Model: qwen-q4km
- Note: DX gets stronger on larger servers; it is relatively weaker on small machines but can still beat Q4
- dx4_2 is a mixed format, 4bit + 2bit, but the output impact is minimal and it achieves higher speed

<p align="center">
  <img src="assets/icon-dx.png" width="180" alt="LLM-SMDX dx">
</p>

## Build options

```sh
JOBS=4 ./build.sh            # Default portable build: -O3 -mtune=native, runtime AVX2 dispatch on x86
MT_NATIVE=1 ./build.sh       # Add -march=native; runs only on this machine
MT_WARN=1 ./build.sh         # Print full compiler warnings (only a count is shown by default)
MT_BIND=1 ./build.sh         # Pin threads across cores by core index at runtime
```

## Directory structure

- `src` C source code
- `shaders` Vulkan compute shaders
- `prebuilt` prebuilt GPU libraries
- `build.sh` build script

## Security

`llm-smdx-http` listens on `127.0.0.1` by default.
Use `-host <addr>` to change the bind address.
Built-in optional Bearer authentication: `-key <token>` or the `MT_HTTP_KEY` environment variable.
Startup is refused when binding to a non-loopback address without a key.
For public deployments, placing it behind a reverse proxy and TLS is still recommended.

## Contact

- Email: 3946205863@qq.com
- QQ: 3946205863

## License

See `LICENSE` for the project license.
See `NOTICE.txt` for third-party notices.
IQ quantization references retain the relevant llama.cpp notices.
