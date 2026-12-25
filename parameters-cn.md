# LLM-SMDX 参数手册

英文版见 [parameters-en.md](parameters-en.md)，扩展包机制见 [ep-cn.md](ep-cn.md)，项目说明见 [README-cn.md](README-cn.md)。

## 基本用法

```sh
./build/llm-smdx-cli -m model.gguf -ctx 2048
./build/llm-smdx-completion -m model.gguf -p "你好" -n 64
./build/llm-smdx-http -m model.gguf -port 10250
```

所有参数均为短横线开头，带值的参数写成 `-参数 值`。命令行参数优先级高于 `build/ccr.json` 中的 R 系列配置。

---

## 一、`llm-smdx-cli` 参数

### 模型

| 参数 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `-m` | `<path>` | 必填 | GGUF 模型文件路径 |

### 性能与算力

| 参数 | 别名 | 取值 | 默认值 | 说明 |
|---|---|---|---|---|
| `-t` | `-cpu-n` | `0..16` | `min(4, 核心数)` | CPU 线程数。8 核同构芯片上 4 线程实测最快，更多线程会被小核拖慢；`0` 时按 4 处理 |
| `-ctx` | — | `8..65536` | `2048` | 上下文窗口长度（token）。越大 KV cache 占用越多 |
| `-pb` | — | `1..512` | 自动 | prefill 批大小，不传时按模型自动推算 |
| `-no-mmap` | — | 开关 | 关 | 权重直接读入堆内存，跳过页缓存。大文件在页缓存易被回收（如 UFS/Android）时加此参数 |
| `-mmap` | — | 开关 | 开 | 显式恢复 mmap 加载，用于覆盖 `-no-mmap` |
| `-avx512` | — | 开关 | 自动 | 启用 AVX512 / AVX512-VNNI 内核。在支持的 x86 CPU 上默认已启用，此参数用于显式开启或覆盖环境变量 |
| `-no-avx512` | — | 开关 | 关 | 关闭 AVX512 / AVX512-VNNI / i8 内核，回退到 AVX2 等路径 |
| `-ag` | — | `1..16` | `4` | 兼容保留参数，当前 CLI 不参与实际调度 |
| `-f32` | — | 开关 | 关 | 强制走 FP32 计算路径 |

AVX512 行为：程序检测 `avx512f` + `avx512bw`，在支持的 x86 设备上默认开启 `MT_AVX512` 与 `MT_VNNI`；`-no-avx512` 同时关闭 `MT_AVX512`、`MT_VNNI`、`MT_I8`。不支持 AVX512 的设备不会默认启用、不会提示、也不会崩溃。仅当 CPU 支持但因环境变量等原因未启用时会打印提示：`检测到设备允许AVX512，可使用-avx512来启用 / Device detected AVX512 support. You can use -avx512 to enable it`。

### 后端与 KV cache

| 参数 | 别名 | 取值 | 默认值 | 说明 |
|---|---|---|---|---|
| `-gpu` | `-gpu-n` | `0..512` | `0` | 卸载 N 层到 GPU 后端（OpenGL / Vulkan 1.1 / GLES / CUDA）。无可用后端时自动回退 CPU |
| `-npu` | `-npu-n` | `0..512` | `0` | 实验性 NPU 卸载层数，也可用环境变量 `MT_NPU=N` |
| `-kv` | `-kv-type` | `f32\|f16\|q8_0\|q5_1\|q4_1\|q4_0` | `f32` | KV cache 量化类型。`f32` 每格 4.0B，`q5_1` 0.75B（精度/内存折中较优），`q4_0` 0.56B（损失大，稳定性差） |

### 采样与生成

| 参数 | 别名 | 取值 | 默认值 | 说明 |
|---|---|---|---|---|
| `-temp` | — | `0..5` | `0.80` | 温度，`0` 为贪心解码 |
| `-topk` | — | `1..4096` | `40` | top-k 采样候选数 |
| `-topp` | — | `0..1` | `0.95` | top-p（核）采样阈值 |
| `-n` | — | `1..8192` | `256` | 最多生成的新 token 数 |
| `-r` | `--repeat-penalty` | `0.5..3.0` | `1.1` | 重复惩罚系数 |
| `-rn` | `--repeat-last-n` | `0..65536` | `64` | 重复惩罚回看的 token 窗口 |
| `-seed` | — | `0..UINT_MAX` | 随机 | 固定随机数种子，`0` 表示按时间取种 |
| `-no-loop` | `--no-loop` | 开关 | 关 | 关闭重复的循环输出停止保护 |

### 提示词

| 参数 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `-system` | `<str>` | 无 | 自定义系统提示词 |
| `-no-system` | 开关 | 关 | 跳过系统提示词 |
| `-no-chatml` | 开关 | 关 | 禁用 ChatML 对话模板，按纯文本处理 |
| `-think` | 开关 | 关 | 兼容保留参数 |

### 内存与安全

| 参数 | 别名 | 取值 | 默认值 | 说明 |
|---|---|---|---|---|
| `-mem-guard` | `-memguard` | `0..65536` MB | `300` | 可用内存低于该值时停止推理，`0` 关闭保护 |
| `-no-error` | — | 开关 | 关 | 跳过启动前的内存预检（内存不足时强行继续，风险自负） |

### HTTP 服务（CLI 内置）

| 参数 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `-http` | — | 开关 | 关 | 在 `13005` 端口启动 OpenAI 风格接口，与当前 CLI 共用同一份上下文，仅限个人使用 |
| `-http-port` | `1..65535` | `13005` | 修改监听端口 |
| `-http-key` | `<str>`（≤256 字符） | 无 | 要求 `Authorization: Bearer <str>`；指定后自动启用 HTTP |
| `-cekv` | `<path>` | 关 | 持久化 KV 缓存文件（mmap），重启后复用系统提示词的 KV |
| `-idsm` | `[kv] [path]` | 关 | 私有磁盘内存池，KV cache 放在预分配文件里，无需 root；默认文件名 `smdx.idsm`，`kv` 表示仅 KV |

### Web UI

| 参数 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `-web` | `<cn\|en> [port]` | 关 | 把 `web/` 目录作为聊天界面提供访问，端口默认 `8080`，自动启用 HTTP 并复用其端口。例：`-web cn 8080` |

### 扩展包

| 参数 | 说明 |
|---|---|
| `-no-ep` | 不加载 `ep/*.sxep` |
| `-ep-yes` | 自动批准要求接管 CLI 主循环的扩展 |
| `-ep-no` | 完全拒绝加载接管型扩展 |

### R 系列优化与调试

| 参数 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `-Rr` | `4bit\|5bit` | `5bit` | Q5_0 权重重排精度。`4bit` 读取字节数约少 1/4，但会重新量化从而改变数值 |
| `-Rrffn` | `4bit\|5bit` | `5bit` | 把 `ffn_down(Q6_K)` 一并压成 int4 |
| `-Rw` | `off\|ffn\|all` | `off` | 权重压成 int4 4-row（约 4.5bit/值）。`ffn` 只压 FFN gate/up/down，`all` 还含 attention 与输出层 |
| `-Rq` | `8bit\|off` | `off` | 把 Q4_K/Q6_K 扩成 1 字节/值以适配 VNNI（仅 x86 AVX2 有效） |
| `-Rk` | `off\|all\|ffn` | `off` | Q4_K-lite 缓存（3.97bit/值）。`ffn` 只压 FFN gate/up，质量风险最小；`all` 含输出层 |
| `-Rc` | `1..1000000` | 关 | 只计算 top-N 个候选 token 行 |
| `-Rcr` | `1..100000` | `16` | 每隔 N 步完整刷新一次候选集合 |
| `-dev` / `-debug` | 开关 | 关 | 打印 `kv_check`、prefill、profile 计时与形状信息 |
| `-v` | 开关 | 关 | 详细加载日志 |

4bit 模式下 prefill 的 down 阶段使用 4-token × 4-row 内核，数值会变化。

### 帮助

| 参数 | 说明 |
|---|---|
| `-h`, `--help` | 打印帮助 |
| `--version` | 打印版本号 |

---

## 二、其他可执行文件

### `llm-smdx-completion`（无聊天模板的裸文本续写）

上面的通用参数大多也支持（部分带 `--` 长名别名），以下为特有或差异项：

| 参数 | 别名 | 默认值 | 说明 |
|---|---|---|---|
| `-p` | `--prompt` | 必填 | 提示词文本，`-` 表示从 stdin 读取 |
| — | `--prompt-file <path>` | 无 | 从文件读取提示词 |
| `-n` | `--n-predict` | `128` | 生成 token 数；`0` 表示只输出 logits |
| `--ctx` / `-ctx` | — | `512` | KV 上下文上限 |
| `--temp` / `-temp` | — | `0.80` | 温度 |
| `--top-k` / `-topk` | — | `40` | `0` 关闭 |
| `--top-p` / `-topp` | — | `0.95` | `1.0` 关闭 |
| `--seed` / `-seed` | — | `0` | `0` 表示按时间取种 |
| `-pb` | — | `64` | prefill 批大小 |
| `-kv` / `--kv` | `-kv-type` | `f32` | 支持 `f32\|f16\|q8_0\|q5_0\|q5_1\|q4_0\|q4_1` |
| `--no-bos` | — | 关 | 不添加 BOS（GPT-2 官方做法） |
| `--no-echo` | — | 关 | 不回显提示词 |
| `--ignore-eos` | — | 关 | 遇到 EOS 后继续生成 |
| `--stop <str>` | — | 无 | 出现该字符串时停止 |
| `--top-k-logits <N>` | — | 关 | 打印最后一个提示词 token 的 top-N logits |

`-system`、`-no-system`、`-no-chatml`、`-think`、`-ag` 等参数在该工具中按兼容性接受。

### `llm-smdx-http`（独立 OpenAI 兼容服务）

| 参数 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `-m` | `<path>` | 必填 | GGUF 模型路径 |
| `-model` | `<name>` | `LLM-SMDX` | 对外暴露的模型名（API 的 `model` 字段） |
| `-host` | `<addr>` | `127.0.0.1` | 绑定 IPv4 地址；绑定非回环地址且未设 `-key` 时拒绝启动 |
| `-port` | `1..65535` | `10250` | 监听端口 |
| `-ctx` | `8..65536` | `2048` | 上下文窗口 |
| `-t` | `0..16` | 自动（核心数×2，至少 4） | CPU 线程数 |
| `-n` | `1..8192` | `512` | 单次请求最多生成 token 数 |
| `-temp` | `0..2` | `0.7` | 默认温度 |
| `-topk` | `0..100000` | `40` | 默认 top-k |
| `-topp` | `(0,1]` | `0.9` | 默认 top-p |
| `-kv` | `f16\|q8_0\|f32` | `f16` | KV cache 类型（注意默认是 f16，与 CLI 的 f32 不同） |
| `-key` | `<token>` | 无 | Bearer 鉴权，也接受 `?key=`；可用环境变量 `MT_HTTP_KEY` |
| `-system` | `<str>` | 无 | 自定义系统提示词 |
| `-cekv` | `<path>` | 关 | 持久化 KV 缓存文件 |
| `-idsm` | `[kv] [path]` | 关 | 磁盘内存池 |
| `-avx512` / `-no-avx512` | 开关 | 自动 | 与 CLI 行为一致 |
| `-h`, `--help` / `--version` | — | — | 帮助 / 版本 |

端点：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions`。

### `llm-smdx-mm` 与 `llm-smdx-ccr`

- `llm-smdx-mm <model.gguf> <image.png> [-n N] [-t N] [-kv type] [-v]`：图片转文字端到端推理。
- `llm-smdx-ccr`：R 系列参数集中配置，`--list` 查看、`--set Rr=ON` 设置、`--reset` 全关、不带参数进交互界面。配置写入 `build/ccr.json`。

---

## 三、环境变量

命令行参数会覆盖对应环境变量。常用的 `MT_*` 变量：

| 变量 | 作用 |
|---|---|
| `MT_AVX512`, `MT_VNNI`, `MT_I8` | AVX512 / VNNI / int8 内核开关，由 `-avx512` / `-no-avx512` 自动设置 |
| `MT_HTTP_KEY` | HTTP 服务的 Bearer 密钥，等价于 `-key` |
| `MT_HTTP_QUEUE_TIMEOUT` | HTTP 生成锁排队等待超时（毫秒），`0` 为无限等待 |
| `MT_BE_MAX` | HTTP 后端并发上限 |
| `MT_WEB_DIR` | 覆盖 Web UI 静态目录 |
| `MT_NPU` | 等价于 `-npu <N>` |
| `MT_GQA` | 设为非空启用 GQA 注意力内核 |
| `MT_USE_DEQ` | 反量化缓存相关开关 |
| `MT_WARMUP` | 启动预热强度（正整数） |
| `MT_BIND`, `MT_BIND_MAIN`, `MT_NO_BIND`, `MT_NO_BIGBIND` | 工作线程绑核策略 |
| `MT_NO_FUSED`, `MT_NO_FUSED2`, `MT_NO_PAIR`, `MT_NO_QK`, `MT_NO_MULTI` | 融合内核的禁用开关（用于排查问题） |
| `MT_Q5R`, `MT_RR_FFN`, `MT_W4`, `MT_X8`, `MT_DX_Q4L`, `MT_CAND` | 对应 `-Rr` / `-Rrffn` / `-Rw` / `-Rq` / `-Rk` / `-Rc` 的底层开关 |
| `MT_CRASH_DBG` | 崩溃调试信息 |

其余 `MT_*` 多为内部调优与日志开关，一般无需手动设置。

---

## 四、交互 Shell 命令

CLI 进入聊天循环后可用：

| 命令 | 说明 |
|---|---|
| `/exit`, `/quit` | 退出 |
| `/clear` | 重置上下文 |
| `/info` | 显示当前状态 |
| `/save <path>` | 导出 KV cache |
| `/load <path>` | 恢复 KV cache |
| `/help` | 查看命令列表 |

---

## 五、构建参数

```sh
JOBS=4 ./build.sh                    # 并行编译任务数，默认 4，范围 1..16
MT_NATIVE=1 ./build.sh               # 加上 -march=native，仅本机运行（默认便携构建 -mtune=native）
MT_WARN=1 ./build.sh                 # 打印编译告警详情（默认只汇总数量）
MT_BIND=1 ./build.sh                 # 运行时按核心序号分散绑核
./build.sh -gpu [1|2|3|4|5|gl|vulkan|gles|cuda|all]   # 选择 GPU 后端
GPU_BACKEND=4 ./build.sh -gpu        # 非交互选择后端
```

默认 CPU 构建产出 `build/llm-smdx-cli`、`build/llm-smdx-http`、`build/llm-smdx-completion` 等约九个可执行文件，总计约 2.6MB（不含模型）。
