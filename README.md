<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <b>当前构建 LLM-SMDX</b>
</p>

## 项目简介

LLM-SMDX 是一个用 C 实现的本地推理运行时
支持 GGUF 与 .mtmd 容器
默认使用 CPU
OpenGL Vulkan OpenGL ES CUDA 为可选后端
编译产物全部使用小写名称
当前版本为技术预览版本 非生产级服务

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

## 文档

- 中文文档 [README-cn.md](README-cn.md)
- English documentation [README-en.md](README-en.md)

## 联系方式

- Email 3946205863@qq.com
- QQ 3946205863

## 许可

项目许可协议见 `LICENSE`
第三方声明见 `NOTICE.txt`
IQ 量化参考 llama.cpp 相关声明保留
