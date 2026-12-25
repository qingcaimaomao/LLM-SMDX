# LLM-SMDX Parameter Reference

Chinese version: [parameters-cn.md](parameters-cn.md). Extension package format: [ep-en.md](ep-en.md). Project overview: [README-en.md](README-en.md).

## Basic Usage

```sh
./build/llm-smdx-cli -m model.gguf -ctx 2048
./build/llm-smdx-completion -m model.gguf -p "Hello" -n 64
./build/llm-smdx-http -m model.gguf -port 10250
```

All options start with a hyphen; options taking a value are written as `-option value`. Command-line options take precedence over the R-series settings in `build/ccr.json`.

---

## 1. `llm-smdx-cli` Options

### Model

| Option | Value | Default | Description |
|---|---|---|---|
| `-m` | `<path>` | required | Path to the GGUF model file |

### Performance & Compute

| Option | Alias | Value | Default | Description |
|---|---|---|---|---|
| `-t` | `-cpu-n` | `0..16` | `min(4, cores)` | CPU threads. 4 threads measured fastest on an 8-core homogeneous chip; more threads get dragged down by little cores. `0` falls back to 4 |
| `-ctx` | — | `8..65536` | `2048` | Context window in tokens. Larger values use more KV cache memory |
| `-pb` | — | `1..512` | auto | Prefill batch size; inferred from the model when omitted |
| `-no-mmap` | — | flag | off | Load weights into the heap instead of using the page cache. Useful when page cache is aggressively reclaimed (e.g. UFS / Android) |
| `-mmap` | — | flag | on | Explicitly re-enable mmap loading, overriding `-no-mmap` |
| `-avx512` | — | flag | auto | Enable AVX512 / AVX512-VNNI kernels. Already on by default on supported x86 CPUs; use it to enable explicitly or override an environment variable |
| `-no-avx512` | — | flag | off | Disable AVX512 / AVX512-VNNI / i8 kernels, falling back to AVX2 and lower paths |
| `-ag` | — | `1..16` | `4` | Compatibility placeholder; currently unused by the CLI scheduler |
| `-f32` | — | flag | off | Force the FP32 compute path |

AVX512 behavior: the program checks `avx512f` + `avx512bw` and enables `MT_AVX512` and `MT_VNNI` by default on supported x86 CPUs. `-no-avx512` clears `MT_AVX512`, `MT_VNNI`, and `MT_I8`. Devices without AVX512 neither enable it nor print a prompt nor crash. A hint is printed only when the CPU supports AVX512 but it is not active: `检测到设备允许AVX512，可使用-avx512来启用 / Device detected AVX512 support. You can use -avx512 to enable it`.

### Backends & KV Cache

| Option | Alias | Value | Default | Description |
|---|---|---|---|---|
| `-gpu` | `-gpu-n` | `0..512` | `0` | Offload N layers to a GPU backend (OpenGL / Vulkan 1.1 / GLES / CUDA). Falls back to CPU if no backend is available |
| `-npu` | `-npu-n` | `0..512` | `0` | Experimental NPU offload layer count; can also be set via `MT_NPU=N` |
| `-kv` | `-kv-type` | `f32\|f16\|q8_0\|q5_1\|q4_1\|q4_0` | `f32` | KV cache quantization type. `f32` is 4.0 B/cell, `q5_1` is 0.75 B (good accuracy/memory trade-off), `q4_0` is 0.56 B (large precision loss, poor stability) |

### Sampling & Generation

| Option | Alias | Value | Default | Description |
|---|---|---|---|---|
| `-temp` | — | `0..5` | `0.80` | Temperature; `0` selects greedy decoding |
| `-topk` | — | `1..4096` | `40` | top-k candidates |
| `-topp` | — | `0..1` | `0.95` | top-p (nucleus) sampling threshold |
| `-n` | — | `1..8192` | `256` | Maximum number of new tokens |
| `-r` | `--repeat-penalty` | `0.5..3.0` | `1.1` | Repetition penalty |
| `-rn` | `--repeat-last-n` | `0..65536` | `64` | Token window for repetition penalty |
| `-seed` | — | `0..UINT_MAX` | random | Fixed RNG seed; `0` means time-based |
| `-no-loop` | `--no-loop` | flag | off | Disable the repetitive-output stop guard |

### Prompt

| Option | Value | Default | Description |
|---|---|---|---|
| `-system` | `<str>` | none | Custom system prompt |
| `-no-system` | flag | off | Skip the system prompt |
| `-no-chatml` | flag | off | Disable the ChatML chat template and treat input as plain text |
| `-think` | flag | off | Compatibility placeholder |

### Memory & Safety

| Option | Alias | Value | Default | Description |
|---|---|---|---|---|
| `-mem-guard` | `-memguard` | `0..65536` MB | `300` | Stop inference when available RAM drops below this threshold; `0` disables the guard |
| `-no-error` | — | flag | off | Skip the pre-flight memory check and continue anyway (at your own risk) |

### HTTP Server (built into CLI)

| Option | Value | Default | Description |
|---|---|---|---|
| `-http` | — | flag | off | Start an OpenAI-style endpoint on port `13005`, sharing this CLI's context; for personal use only |
| `-http-port` | `1..65535` | `13005` | Change the listen port |
| `-http-key` | `<str>` (max 256 chars) | none | Require `Authorization: Bearer <str>`; specifying it also enables HTTP |
| `-cekv` | `<path>` | off | Persistent KV cache file (mmap); reuse system-prompt KV across restarts |
| `-idsm` | `[kv] [path]` | off | Private disk-backed memory pool; KV cache lives in a preallocated file with no root required. Default filename `smdx.idsm`; `kv` means KV only |

### Web UI

| Option | Value | Default | Description |
|---|---|---|---|
| `-web` | `<cn\|en> [port]` | off | Serve the `web/` folder as a chat UI on port `8080` by default; automatically enables HTTP and reuses its port. Example: `-web cn 8080` |

### Extensions

| Option | Description |
|---|---|
| `-no-ep` | Do not load `ep/*.sxep` packages |
| `-ep-yes` | Automatically approve extensions that request to take over the CLI loop |
| `-ep-no` | Refuse to load takeover extensions at all |

### R-Series Optimizations & Debug

| Option | Value | Default | Description |
|---|---|---|---|
| `-Rr` | `4bit\|5bit` | `5bit` | Q5_0 weight reorder precision. `4bit` reads about 1/4 fewer bytes but re-quantizes, changing values |
| `-Rrffn` | `4bit\|5bit` | `5bit` | Also compress `ffn_down(Q6_K)` to int4 |
| `-Rw` | `off\|ffn\|all` | `off` | Compress weights to int4 4-row (~4.5 bit/val). `ffn` packs only FFN gate/up/down; `all` also packs attention and the output head |
| `-Rq` | `8bit\|off` | `off` | Widen Q4_K/Q6_K to 1 byte/val for VNNI (x86 AVX2 hosts only) |
| `-Rk` | `off\|all\|ffn` | `off` | Q4_K-lite cache (3.97 bit/val). `ffn` packs only FFN gate/up with the least quality risk; `all` includes the output layer |
| `-Rc` | `1..1000000` | off | Compute only the top-N candidate token rows |
| `-Rcr` | `1..100000` | `16` | Fully refresh the candidate set every N steps |
| `-dev` / `-debug` | flag | off | Print `kv_check`, prefill, and profile timings plus shape details |
| `-v` | flag | off | Verbose loader logs |

In 4bit mode the prefill down stage uses a 4-token × 4-row kernel, which changes numerical values.

### Help

| Option | Description |
|---|---|
| `-h`, `--help` | Print help |
| `--version` | Print version |

---

## 2. Other Executables

### `llm-smdx-completion` (raw text completion, no chat template)

Most common options above are also accepted (some with `--` long aliases). Differences and tool-specific options:

| Option | Alias | Default | Description |
|---|---|---|---|
| `-p` | `--prompt` | required | Prompt text; `-` reads from stdin |
| — | `--prompt-file <path>` | none | Read prompt from a file |
| `-n` | `--n-predict` | `128` | Tokens to generate; `0` prints logits only |
| `--ctx` / `-ctx` | — | `512` | KV context limit |
| `--temp` / `-temp` | — | `0.80` | Temperature |
| `--top-k` / `-topk` | — | `40` | `0` disables top-k |
| `--top-p` / `-topp` | — | `0.95` | `1.0` disables top-p |
| `--seed` / `-seed` | — | `0` | `0` means time-based |
| `-pb` | — | `64` | Prefill batch size |
| `-kv` / `--kv` | `-kv-type` | `f32` | Accepts `f32\|f16\|q8_0\|q5_0\|q5_1\|q4_0\|q4_1` |
| `--no-bos` | — | off | Do not add BOS (official GPT-2 way) |
| `--no-echo` | — | off | Do not echo the prompt |
| `--ignore-eos` | — | off | Keep generating after EOS |
| `--stop <str>` | — | none | Stop when this string appears |
| `--top-k-logits <N>` | — | off | Print top-N logits of the last prompt token |

`-system`, `-no-system`, `-no-chatml`, `-think`, and `-ag` are accepted for CLI compatibility.

### `llm-smdx-http` (standalone OpenAI-compatible server)

| Option | Value | Default | Description |
|---|---|---|---|
| `-m` | `<path>` | required | GGUF model path |
| `-model` | `<name>` | `LLM-SMDX` | Served model name (API `model` field) |
| `-host` | `<addr>` | `127.0.0.1` | IPv4 bind address; refuses to start on a non-loopback address without `-key` |
| `-port` | `1..65535` | `10250` | Listen port |
| `-ctx` | `8..65536` | `2048` | Context window |
| `-t` | `0..16` | auto (`cores*2`, min 4) | CPU threads |
| `-n` | `1..8192` | `512` | Max new tokens per request |
| `-temp` | `0..2` | `0.7` | Default temperature |
| `-topk` | `0..100000` | `40` | Default top-k |
| `-topp` | `(0,1]` | `0.9` | Default top-p |
| `-kv` | `f16\|q8_0\|f32` | `f16` | KV cache type (note: defaults to `f16`, unlike the CLI's `f32`) |
| `-key` | `<token>` | none | Bearer token, also accepts `?key=`; can be set via `MT_HTTP_KEY` |
| `-system` | `<str>` | none | Custom system prompt |
| `-cekv` | `<path>` | off | Persistent KV cache file |
| `-idsm` | `[kv] [path]` | off | Disk-backed memory pool |
| `-avx512` / `-no-avx512` | flag | auto | Same behavior as in the CLI |
| `-h`, `--help` / `--version` | — | — | Help / version |

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`.

### `llm-smdx-mm` and `llm-smdx-ccr`

- `llm-smdx-mm <model.gguf> <image.png> [-n N] [-t N] [-kv type] [-v]`: end-to-end image-to-text inference.
- `llm-smdx-ccr`: centralized configuration for R-series options — `--list` to view, `--set Rr=ON` to set, `--reset` to turn all off, no arguments for an interactive menu. Writes `build/ccr.json`.

---

## 3. Environment Variables

Command-line options override corresponding environment variables. Common `MT_*` variables:

| Variable | Purpose |
|---|---|
| `MT_AVX512`, `MT_VNNI`, `MT_I8` | AVX512 / VNNI / int8 kernel switches, set automatically by `-avx512` / `-no-avx512` |
| `MT_HTTP_KEY` | Bearer key for the HTTP server, equivalent to `-key` |
| `MT_HTTP_QUEUE_TIMEOUT` | Timeout in milliseconds for waiting on the HTTP generation lock; `0` waits indefinitely |
| `MT_BE_MAX` | HTTP backend concurrency cap |
| `MT_WEB_DIR` | Override the Web UI static directory |
| `MT_NPU` | Equivalent to `-npu <N>` |
| `MT_GQA` | Set to any non-empty value to enable the GQA attention kernel |
| `MT_USE_DEQ` | Dequantization cache switch |
| `MT_WARMUP` | Startup warm-up intensity (positive integer) |
| `MT_BIND`, `MT_BIND_MAIN`, `MT_NO_BIND`, `MT_NO_BIGBIND` | Worker thread CPU pinning policy |
| `MT_NO_FUSED`, `MT_NO_FUSED2`, `MT_NO_PAIR`, `MT_NO_QK`, `MT_NO_MULTI` | Disable specific fused kernels (for troubleshooting) |
| `MT_Q5R`, `MT_RR_FFN`, `MT_W4`, `MT_X8`, `MT_DX_Q4L`, `MT_CAND` | Low-level switches behind `-Rr` / `-Rrffn` / `-Rw` / `-Rq` / `-Rk` / `-Rc` |
| `MT_CRASH_DBG` | Crash debugging output |

Other `MT_*` variables are internal tuning and logging switches that normally need no manual adjustment.

---

## 4. Interactive Shell Commands

Available inside the CLI chat loop:

| Command | Description |
|---|---|
| `/exit`, `/quit` | Leave the shell |
| `/clear` | Reset context |
| `/info` | Show current state |
| `/save <path>` | Dump KV cache |
| `/load <path>` | Restore KV cache |
| `/help` | List commands |

---

## 5. Build Options

```sh
JOBS=4 ./build.sh                    # parallel compile jobs, default 4, range 1..16
MT_NATIVE=1 ./build.sh               # add -march=native for this machine only (default is portable -mtune=native)
MT_WARN=1 ./build.sh                 # print full compiler warnings (default: summary only)
MT_BIND=1 ./build.sh                 # pin runtime workers by core index
./build.sh -gpu [1|2|3|4|5|gl|vulkan|gles|cuda|all]   # choose a GPU backend
GPU_BACKEND=4 ./build.sh -gpu        # non-interactive backend selection
```

The default CPU build produces about nine executables including `build/llm-smdx-cli`, `build/llm-smdx-http`, and `build/llm-smdx-completion`, totaling roughly 2.6 MB (excluding model files).
