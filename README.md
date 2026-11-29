<p align="center">
  <img src="assets/icon.png" width="132" alt="LLM-SMDX">
</p>

<h1 align="center">LLM-SMDX</h1>

<p align="center">
  <b>Current build: LLM-SMDX (Overlord Among Chickens)</b><br>
  当前构建：LLM-SMDX-JZBW
</p>

## Documentation / 文档

- 中文：[README-cn.md](README-cn.md)
- English: [README-en.md](README-en.md)

## Quick start / 快速开始

```sh
tar xzf LLM-SMDX.tar.gz
cd LLM-SMDX
./build.sh
./build/llm-smdx-cli -m /path/to/model.gguf -ctx 2048 -kv f16
```

CPU-only by default. GPU backends: `./build.sh -gpu`. See the language-specific README for build options, naming rules, performance data and license terms.

默认只编 CPU；GPU 后端用 `./build.sh -gpu`。构建参数、命名规则、性能数据和许可证以对应语言 README 为准。
