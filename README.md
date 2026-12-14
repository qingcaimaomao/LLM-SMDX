<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <b>当前构建 LLM-SMDX</b>
</p>

## 文档

- 中文文档 [README-cn.md](README-cn.md)
- English documentation [README-en.md](README-en.md)
- 扩展包文档 [ep-cn.md](ep-cn.md)
- Extension package documentation [ep-en.md](ep-en.md)
- 官方模型页网站:https://qingcai.l2.ink/model.php
- Official model page website:https://qingcai.l2.ink/model.php
- bug反馈:https://qingcai.l2.ink/bug.php
- bug reports:https://qingcai.l2.ink/bug.php
### 注意:官方网站服务器会不定时维护/Note: The official website servers undergo maintenance from time to time
- 我们拥有vLLM的性能，ollama的下载工具，llama.cpp的优化与支持，我们的性能永远是未知/We possess vLLM's performance, Ollama's download tool, and llama.cpp's optimization and support. Our performance limit is forever unknown.

## 项目简介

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

LLM-SMDX 是一个用 C 实现的本地推理运行时
支持 GGUF 与 .mtmd 容器
默认使用 CPU
OpenGL Vulkan OpenGL ES CUDA 为可选后端
编译产物全部使用小写名称
当前版本为技术预览版本 非生产级服务
本项目一小部分代码使用了AI辅助，但是已经过人工审查

## 获取源码

```sh
git clone https://github.com/qingcaimaomao/LLM-SMDX.git
cd LLM-SMDX
```

## 编译

```sh
./build.sh
```

默认编译 CPU 版本
启用 GPU 后端

```sh
./build.sh -gpu
```

编译产物位于 `build/`
主程序为 `build/llm-smdx-cli`
GPU 动态库位于 `build/lib/`
运行时会自动加载

## 运行

```sh
./build/llm-smdx-cli -m model.gguf -ctx 2048 -kv f16
```

常用工具

```sh
./build/llm-smdx-http -m model.gguf -port 10250 -ctx 2048 -kv f16
./build/llm-smdx-completion -m model.gguf -p "你好" -n 64
./build/llm-smdx-mm model.gguf image.png
```

## 目录结构

- `src` C 源码
- `shaders` Vulkan compute shader
- `prebuilt` x86_64 Linux 预编译 GPU 库
- `build.sh` 编译脚本

## 联系方式

- Email 3946205863@qq.com
- QQ 3946205863

## 许可

项目许可协议见 `LICENSE`
第三方声明见 `NOTICE.txt`
IQ 量化参考 llama.cpp 相关声明保留
