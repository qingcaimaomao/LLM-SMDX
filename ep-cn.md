# SXEP 扩展包格式

LLM-SMDX 的扩展机制。`.sxep` 是一个未压缩的 ZIP 包，里面装 C 源码、头文件或 shell 脚本，CLI 启动时现场编译成 `.so` 动态库加载，编译结果按内容哈希缓存，第二次启动直接复用。

## 最小例子

先看结构，规则放后面。`hello.sxep` 解开是三个文件：

```
sxep.json     包名、版本、描述
config.json   load 列表 + 权限白名单
src/init.sh   被 load 引用的脚本
```

`sxep.json`：

```json
{ "name": "hello", "version": "1.0", "desc": "示例扩展包" }
```

`config.json`：

```json
{ "load": ["src/init.sh"] }
```

`src/init.sh`：

```sh
#!/bin/sh
echo "hello from extension (host: $(uname -s)/$(uname -m))"
```

打包要用不压缩方式：

```sh
cd pkg && zip -0 ../hello.sxep sxep.json config.json src/init.sh
```

`-0` 是 store、不压缩，这个参数必须加。解析器只认未压缩条目（method 0），deflate 打出来的包读不出内容。打包时先 `cd` 进源文件目录再打，保证 zip 里的路径是 `src/init.sh` 而不是带上外部目录前缀。

把 `.sxep` 丢进运行目录下的 `ep/`，启动 CLI 就加载。shell 类型的包启动时执行一次，输出打到 stdout。

## 包结构

`.sxep` 里认两个固定文件，其余文件由 `config.json` 的 `load` 列表引用：

| 文件 | 必选 | 作用 |
|---|---|---|
| `sxep.json` | 否 | 元数据，目前只读 `name`，`version`、`desc` 留着给人看 |
| `config.json` | 否 | `load` 列表、`permissions` 白名单 |

没有 `config.json` 的包会被当成空包，打印一个 `OK` 完事。

## config.json

```json
{
  "permissions": ["log", "cfg:read"],
  "load": ["src/demo.c"]
}
```

两个字段。

`load` 列出的文件按后缀分三种：

- `.c` 编译进 `.so`
- `.h` 解到临时目录，供 `.c` 用 `#include` 引用
- `.sh` 全部拼在一起执行一次，脚本里能拿到 `$SXEP_NAME` 环境变量

路径里带 `..` 直接报错，防路径穿越。至少要有一个 `.c` 才会触发编译，光有 `.sh` 就是纯脚本包。

`permissions` 是白名单，下一节单独说。`config.json` 里其他字段（比如 `data`）现在没人读，写上去只是占位。

## 权限白名单

扩展默认什么也干不了，`sxep_main` 里拿到的 API 函数指针是空的。声明了对应权限，对应的函数才会被填上。声明了没实现的，调用时撞空指针，所以写包要按权限来。

| 权限 | 生效的东西 |
|---|---|
| `log` | `api->log` |
| `cfg` / `cfg:*` | `cfg_get_int`、`cfg_set_int`、`cfg_get_float`、`cfg_set_float` |
| `hook:*` | CLI 会调你的 `sxep_on_prompt` |
| `takeover` / `takeover:*` | `read_line`、`infer`、`print` |
| `full` / `full:*` | log + cfg + kernel + hook |

`kernel:*` 和 `hook_register` 在 API 结构里留了位，但宿主这边还没实现，声明了也拿不到函数。`full` 展开成 log+cfg+kernel+hook，`takeover` 展开成 log+cfg+hook 再加上 read_line/infer/print。

后缀 `:*` 是预留的限定符（比如 `cfg:threads` 表示只给 threads 一项），现在被忽略，带不带都按整类权限处理。

## C 扩展怎么写

C 扩展要 `#include "mt_ep_api.h"`，这个头文件编译时自动生成到临时目录，不用自己带。

必须导出 `sxep_main`：

```c
#include "mt_ep_api.h"
#include <stdio.h>

int sxep_main(sxep_api *api){
    if(!api || api->abi_version != SXEP_ABI) return SXEP_EINVAL;
    if(!api->log || !api->cfg_get_int) return SXEP_EPERM;

    int th  = api->cfg_get_int(api->host, "threads", 0);
    int ctx = api->cfg_get_int(api->host, "ctx", 0);
    char b[160];
    snprintf(b, sizeof b, "threads=%d ctx=%d", th, ctx);
    api->log(api->host, 0, b);
    return SXEP_OK;
}
```

返回 `SXEP_OK` 才加载成功。`SXEP_EPERM` 会报权限没声明，`SXEP_ENOSYS` 报宿主不支持，`SXEP_EINVAL` 报参数错（多半是 ABI 对不上）。

### 可选导出

除了 `sxep_main`，还能导出这几个，缺了就当没这功能：

- `uint32_t sxep_abi(void)` 返回 ABI 版本，导出了就必须等于 `SXEP_ABI`（现在是 1），对不上直接拒载
- `void sxep_on_model(const char *path, int n_layers, int n_embd, int n_vocab)` 模型加载完成后调一次
- `int sxep_on_prompt(const char *text)` 每次用户输入后调，返回非 0 取消这一轮生成，要 `hook` 权限才会被调
- `int sxep_loop(sxep_api *api)` 接管主循环，要 `takeover` 权限

### sxep_api 里有什么

```c
typedef struct sxep_api {
    uint32_t    abi_version;   // = 1
    const char *package;       // 包名
    void       *host;          // 传回给 log/cfg 等函数的不透明句柄

    void  (*log)(void *host, int level, const char *msg);

    int   (*cfg_get_int)(void *host, const char *key, int def);
    int   (*cfg_set_int)(void *host, const char *key, int val);
    float (*cfg_get_float)(void *host, const char *key, float def);
    int   (*cfg_set_float)(void *host, const char *key, float val);

    int   (*kernel_register)(void *host, const char *name, void *fn);          // 未实现
    int   (*hook_register)(void *host, const char *name, void *fn, void *user); // 未实现

    char *(*read_line)(void *host);   // 读一行 stdin，去换行
    int   (*infer)(void *host, const char *prompt, char *out, int cap); // 走模型生成，返回 token 数
    void  (*print)(void *host, const char *text);  // 输出到 stdout
} sxep_api;
```

`cfg_get_int` 能读的 key 是固定的：`threads`、`ctx`、`top_k`、`n_predict`、`kv_type`、`gpu_layers`、`repeat_last_n`、`prefill_batch`、`npu_layers`、`mem_guard_mb`。float 那组是 `temp`、`top_p`、`repeat_penalty`。不在列表里的 key，get 返回默认值，set 返回 EINVAL。

## 编译与缓存

加载时先探测编译器，按 `clang`、`gcc`、`cc` 的顺序找，找不到报错。编译命令：

```
clang -O2 -fPIC -shared -fvisibility=hidden -pthread -w -I<tmp> -o out.so src/*.c -lm
```

`-fvisibility=hidden` 意味着只有 `SXEP_EXPORT` 标过的符号对外可见，私有函数默认藏起来。

缓存按内容哈希：把缓存 tag（`sxep-cache-1`）、ABI 版本、每个 `.c/.h` 的相对路径和内容喂进 FNV-1a，得到一个 64 位 key，缓存文件落在 `ep/cache/<包名>-<16位hex>.so`。内容没变就命中缓存直接 dlopen，跳过编译。临时目录是 `ep/tmp/<包名>-<pid>/`，编译完的 `.so` 改名挪进 cache，临时目录清掉。

所以改包里的源码会换缓存 key、重新编译；只改 `sxep.json` 的 desc 不影响缓存。

## 加载顺序和生命周期

CLI 启动时（除非 `-no-ep`）扫一遍运行目录下的 `ep/`，按文件名字典序加载每个 `.sxep`。单个包的处理顺序：

1. 读 `sxep.json` 拿名字
2. 读 `config.json` 拿权限和 load 列表
3. 有 `.c` 就编译/缓存，dlopen，调 `sxep_main`
4. 有 `.sh` 就执行
5. 打印 `[包名]OK` 或错误

之后模型加载完调 `sxep_on_model`，每次输入调 `sxep_on_prompt`。

## 接管（takeover）

带 `takeover` 权限的包可以抢走 CLI 主循环，自己写 REPL。典型写法：

```c
int sxep_loop(sxep_api *api){
    char out[8192];
    api->print(api->host, "\n=== custom loop ===\n");
    for(;;){
        api->print(api->host, "sxep> ");
        char *line = api->read_line(api->host);
        if(!line) break;
        if(!strcmp(line, "/quit")) break;
        int n = api->infer(api->host, line, out, sizeof out);
        if(n >= 0) api->print(api->host, out);
    }
    return 0;
}
```

`sxep_loop` 执行前，宿主会通过 `mt_ep_set_infer` 把真正的推理函数塞进来，所以 `api->infer` 调的是模型本身。

要不要交出控制权，取决于命令行：

- `-ep-yes` 直接交
- `-ep-no` 不交，而且加载阶段就把 takeover 包跳过
- 都没给，交互问 `Allow? [y/N]`，输 y 才交
- stdin 不是 tty 又没给 `-ep-yes`，拒绝并提示

拒绝了就继续走内置的聊天循环。

## CLI 参数

- `-no-ep` 整个不加载 `ep/*.sxep`
- `-ep-yes` 自动批准接管
- `-ep-no` 拒绝接管，takeover 包加载时直接跳过

## 参考示例

`ep/` 下有三个：

- `hello.sxep` 纯 shell，启动打印一行
- `examples/c-demo.sxep` C 扩展，读 threads/ctx 配置并打日志
- `examples/tinyloop.sxep` takeover，自己画一个 `sxep>` 提示符的 REPL
