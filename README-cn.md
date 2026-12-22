<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <img src="assets/icon-mark.png" width="220" alt="LLM-SMDX mark">
</p>

<p align="center">
  <i>这只鸡试图在自己的脑子里运行 chicken-401B 模型，结果熟了 🍗</i><br>
  <b>算力参数:</b><br>
  大脑处理器: chicken-KFC10<br>
  大脑主频: 吃米频率 5.0GHz<br>
  内存: 200g 鸡脑容量<br>
  散热系统: 自然风冷<br>
  <b>失败原因:</b> 由于 401B 模型参数量过大，大脑算力过载，引发热失控，最终变成了一道美味的 KFC 吮指原味鸡。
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
  用 C 实现的 GGUF / .mtmd 推理运行时<br>
  默认使用 CPU<br>
  OpenGL Vulkan 1.1 OpenGL ES CUDA 为可选后端
</p>

中文文档为本文件/English [README-en.md](README-en.md)

## 项目简介

LLM-SMDX 是一个偏工程向的本地推理运行时
不依赖 Python
不依赖 PyTorch
编译后为若干命令行工具
支持 GGUF 与 .mtmd 
包含 BPE tokenizer
包含 KV cache
包含量化权重
包含 OpenAI 兼容 HTTP 接口
包含多模态图片输入路径
支持 Vulkan 1.1 后端

## 优点

- 轻量
- 硬盘占用少
- CPU 版九个可执行文件仅占约 2.6MB 不含模型文件
- 无 Python 与 PyTorch 运行时依赖
- 默认使用 CPU 后端
- 可选 Vulkan 1.1 compute shader 后端

## 获取源码

```sh
git clone https://github.com/qingcaimaomao/LLM-SMDX.git
cd LLM-SMDX
```

## 编译
支持 GCC 与 Clang
```sh
./build.sh
```
内存受限环境可设置 `JOBS=2`
多核环境可设置 `JOBS=8`
启用 GPU 后端
```sh
./build.sh -gpu
```
GPU 后端支持
OpenGL
Vulkan 1.1
OpenGL ES
CUDA
Vulkan 后端使用 Vulkan 1.1

## 运行

交互式 CLI
```sh
./build/llm-smdx-cli -m model.gguf -ctx 2048            # KV 默认 f32，-kv f16 可省一半内存
```

单次续写
```sh
./build/llm-smdx-completion -m model.gguf -p "你好" -n 64
```

HTTP 服务
```sh
./build/llm-smdx-http -m model.gguf -port 10250 -ctx 2048 -kv f32   # 服务端 KV 默认 f16，内存紧张时可保持默认
```

多模态输入
```sh
./build/llm-smdx-mm model.gguf image.png
```

交互式 CLI 直接写图片标记，可带问题，也可只发图片
```sh
>>> [picture:/path/to.jpg] 这是什么
>>> [picture:/path/to.jpg]
```
模型不含视觉塔(mmproj)时输出 `<不支持图片输入>`。

## 构建产物
- `build/llm-smdx-cli`
- `build/llm-smdx-http`
- `build/llm-smdx-completion`
- `build/llm-smdx-mtmd`
- `build/llm-smdx-weight`
- `build/llm-smdx-gpu`
- `build/llm-smdx-npu`
- `build/llm-smdx-mm`
- `build/llm-smdx-ccr`
- `build/lib/libllm-smdx_gpu_*.so`
- `build/ccr.json`（默认全 OFF，编译后自动生成，已存在则不覆盖）

## CCR 配置

`./build/llm-smdx-ccr` 用于统一设置 R 系列优化参数，无需每次手写命令行参数。

```sh
./build/llm-smdx-ccr            # 交互式选择界面，↑↓ 选择，空格/Enter 切换 ON/OFF，q 退出
./build/llm-smdx-ccr --list     # 查看当前配置
./build/llm-smdx-ccr --set Rr=ON
./build/llm-smdx-ccr --reset    # 全部恢复 OFF
```

选项置为 `ON` 后，`llm-smdx-cli`、`llm-smdx-http`、`llm-smdx-completion`、`llm-smdx-mm` 启动时自动读取 `build/ccr.json` 并启用对应参数；命令行显式传入 `-Rr` / `-Rrffn` 等参数时以命令行优先。默认全部 OFF，保持原始行为。

## 实测成绩

测试条件
- 模型 Qwen2.5-0.5B-Instruct Q4_K_M
- KV cache f32(默认)
- 上下文 512
- 温度 0

手机 ARM64，8 核 A53/A55 同构，P60处理器，无 dotprod 无 i8mm
- 30.7 tok/s极限，-Rr 4bit -Rrffn 4bit
- 23.7 tok/s，只开 -Rr 4bit，4bit记录
- 19.76 tok/s，其他多次落在 17 到 19
- llama.cpp -t 4，Prompt 23.8 到 26.0 t/s，Gen 12.3 到 12.6 tok/s

X86 / AMD EPYC 9K65 192 / 4核 / 8GB内存
## 64并发
- x86_64 云主机clang SMDX / 199.6tok/s
- x86_64 vLLM-CPU / 173.6 tok/s

## DX量化数据
## 一号机
- 服务器:X86 / Xeon Platinum 8582C / 2vCPU / 4G内存
- Q4KM:45.0 tok/s
- dx4_2:63.3 tok/s
- 输出:正常，dx4_2和正常Q4KM无太大区别
- 模型:qwen-q4km
## 二号机
- 服务器:X86 / Xeon Platinum 8457C / 2vCPU / 4G内存
- dx4_2磁盘文件大小:276.8 MB
- Q4KM磁盘文件大小:379.4 MB
- dx4_2数据27.96 tok/s
- Q4KM数据:24.89 tok/s
- 输出:正常，dx4_2和正常Q4KM无太大区别
- 模型:qwen-q4km
- 注意:dx在越大的服务器上就越强，在小机器上反而比较弱但还是可以超过Q4
- dx4_2是一种混合格式，4bit+2bit，但是输出影响无太大区别，可以达到更快的速度

<p align="center">
  <img src="assets/icon-dx.png" width="180" alt="LLM-SMDX dx">
</p>

## 构建选项

```sh
JOBS=4 ./build.sh            # 默认便携构建：-O3 -mtune=native，x86 运行时派发 AVX2
MT_NATIVE=1 ./build.sh       # 加上 -march=native，只在本机运行
MT_WARN=1 ./build.sh         # 打印编译告警详情（默认只汇总数量）
MT_BIND=1 ./build.sh         # 运行时按核心序号分散绑核
```

## 目录结构

- `src` C 源码
- `shaders` Vulkan compute shader
- `prebuilt` 预编译 GPU 库
- `build.sh` 编译脚本

## 安全说明

`llm-smdx-http` 默认监听 `127.0.0.1`
可用 `-host <addr>` 改绑定地址
内置可选 Bearer 鉴权：`-key <token>` 或环境变量 `MT_HTTP_KEY`
绑定非回环地址但未设置 key 时拒绝启动
公网部署仍建议置于反向代理与 TLS 之后

## 联系方式

- Email 3946205863@qq.com
- QQ 3946205863

## 许可

项目许可协议见 `LICENSE`
第三方声明见 `NOTICE.txt`
IQ 量化参考 llama.cpp 相关声明保留
