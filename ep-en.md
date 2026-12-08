# SXEP Extension Packages

LLM-SMDX's extension mechanism. A `.sxep` file is an uncompressed ZIP holding C source, headers, or shell scripts. The CLI compiles them into a shared library at startup, loads it, and caches the result by content hash so the next launch reuses it.

## A minimal example

Structure first, rules after. `hello.sxep` unpacks to three files:

```
sxep.json     name, version, description
config.json   load list + permission whitelist
src/init.sh   the script referenced by load
```

`sxep.json`:

```json
{ "name": "hello", "version": "1.0", "desc": "example package" }
```

`config.json`:

```json
{ "load": ["src/init.sh"] }
```

`src/init.sh`:

```sh
#!/bin/sh
echo "hello from extension (host: $(uname -s)/$(uname -m))"
```

Pack it uncompressed:

```sh
cd pkg && zip -0 ../hello.sxep sxep.json config.json src/init.sh
```

`-0` means store, no compression. The flag is required; the reader only accepts stored entries (method 0), and a deflated package comes back unreadable. `cd` into the source directory first so the zip holds `src/init.sh` rather than an external path prefix.

Drop the `.sxep` into an `ep/` directory next to the binary and start the CLI. Shell-only packages run once at startup and write to stdout.

## Package layout

Two fixed files are recognized; everything else is referenced by the `load` list in `config.json`:

| File | Required | Purpose |
|---|---|---|
| `sxep.json` | no | metadata; only `name` is read today, `version` and `desc` are for humans |
| `config.json` | no | `load` list, `permissions` whitelist |

A package without `config.json` counts as empty and just prints `OK`.

## config.json

```json
{
  "permissions": ["log", "cfg:read"],
  "load": ["src/demo.c"]
}
```

Two fields.

The `load` entries split by extension:

- `.c` compiled into the `.so`
- `.h` extracted to the temp dir for `#include`
- `.sh` concatenated and run once; the script sees `$SXEP_NAME`

A path containing `..` is rejected to stop path traversal. You need at least one `.c` to trigger compilation; `.sh`-only is a pure script package.

`permissions` is the whitelist, covered next. Anything else in `config.json` (say, `data`) is ignored for now; it's a placeholder.

## Permission whitelist

Extensions start with nothing; the API function pointers inside `sxep_main` are null. Declare a permission and the matching functions get filled in. Declare something that isn't implemented and you'll hit a null pointer at call time, so write to the permission you actually have.

| Permission | What it unlocks |
|---|---|
| `log` | `api->log` |
| `cfg` / `cfg:*` | `cfg_get_int`, `cfg_set_int`, `cfg_get_float`, `cfg_set_float` |
| `hook:*` | the CLI will call your `sxep_on_prompt` |
| `takeover` / `takeover:*` | `read_line`, `infer`, `print` |
| `full` / `full:*` | log + cfg + kernel + hook |

`kernel:*` and `hook_register` have slots in the API struct but the host hasn't implemented them, so declaring them gets you nothing. `full` expands to log+cfg+kernel+hook; `takeover` expands to log+cfg+hook plus read_line/infer/print.

The `:*` suffix is a reserved qualifier (say `cfg:threads` to grant only that key). It's ignored today, so the whole category is granted either way.

## Writing a C extension

Include `"mt_ep_api.h"`; the header is generated into the temp dir at build time, so you don't ship it.

Export `sxep_main`, it's mandatory:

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

Return `SXEP_OK` to load. `SXEP_EPERM` reports a missing permission, `SXEP_ENOSYS` means the host doesn't support the feature, `SXEP_EINVAL` means a bad argument (usually an ABI mismatch).

### Optional exports

Besides `sxep_main` you can export these; if they're missing, that feature just doesn't exist:

- `uint32_t sxep_abi(void)` returns the ABI version; if exported it must equal `SXEP_ABI` (currently 1), otherwise the load is rejected
- `void sxep_on_model(const char *path, int n_layers, int n_embd, int n_vocab)` called once after the model loads
- `int sxep_on_prompt(const char *text)` called after every user input; return non-zero to cancel the turn; needs the `hook` permission
- `int sxep_loop(sxep_api *api)` takes over the main loop; needs `takeover`

### Inside sxep_api

```c
typedef struct sxep_api {
    uint32_t    abi_version;   // = 1
    const char *package;       // package name
    void       *host;          // opaque handle passed back to log/cfg etc.

    void  (*log)(void *host, int level, const char *msg);

    int   (*cfg_get_int)(void *host, const char *key, int def);
    int   (*cfg_set_int)(void *host, const char *key, int val);
    float (*cfg_get_float)(void *host, const char *key, float def);
    int   (*cfg_set_float)(void *host, const char *key, float val);

    int   (*kernel_register)(void *host, const char *name, void *fn);          // not implemented
    int   (*hook_register)(void *host, const char *name, void *fn, void *user); // not implemented

    char *(*read_line)(void *host);   // read a stdin line, strip the newline
    int   (*infer)(void *host, const char *prompt, char *out, int cap); // run the model, return token count
    void  (*print)(void *host, const char *text);  // write to stdout
} sxep_api;
```

`cfg_get_int` accepts a fixed set of keys: `threads`, `ctx`, `top_k`, `n_predict`, `kv_type`, `gpu_layers`, `repeat_last_n`, `prefill_batch`, `npu_layers`, `mem_guard_mb`. The float set is `temp`, `top_p`, `repeat_penalty`. Unknown keys return the default on get, EINVAL on set.

## Build and cache

Loading probes for a compiler in this order: `clang`, `gcc`, `cc`. None found, it errors out. The compile command:

```
clang -O2 -fPIC -shared -fvisibility=hidden -pthread -w -I<tmp> -o out.so src/*.c -lm
```

`-fvisibility=hidden` means only symbols marked `SXEP_EXPORT` are visible; private functions stay hidden by default.

The cache key is a content hash: the cache tag (`sxep-cache-1`), the ABI version, and every `.c/.h` relative path and contents go into FNV-1a for a 64-bit key. The cached library lands at `ep/cache/<name>-<16-hex>.so`. Unchanged content hits the cache and dlopens directly, skipping the compiler. The temp dir is `ep/tmp/<name>-<pid>/`; the compiled `.so` is renamed into the cache and the temp dir removed.

So editing source changes the key and forces a rebuild; changing only `sxep.json` desc does not.

## Load order and lifecycle

At startup (unless `-no-ep`) the CLI scans `ep/` in the working directory and loads every `.sxep` in filename order. Per package:

1. read `sxep.json` for the name
2. read `config.json` for permissions and the load list
3. if there's a `.c`: compile/cache, dlopen, call `sxep_main`
4. if there's a `.sh`: run it
5. print `[name]OK` or the error

After that, `sxep_on_model` fires once the model is loaded, and `sxep_on_prompt` fires on every input.

## Takeover

A package with the `takeover` permission can seize the CLI's main loop and run its own REPL. Typical shape:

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

Before `sxep_loop` runs, the host injects the real inference function via `mt_ep_set_infer`, so `api->infer` talks to the model itself.

Whether control is handed over depends on the command line:

- `-ep-yes` hand it over
- `-ep-no` refuse, and skip takeover packages at load time
- neither: ask interactively `Allow? [y/N]`, y to allow
- stdin isn't a tty and `-ep-yes` wasn't passed: refuse with a hint

Refused, it falls back to the built-in chat loop.

## CLI flags

- `-no-ep` don't load `ep/*.sxep` at all
- `-ep-yes` auto-approve takeover
- `-ep-no` refuse takeover; takeover packages are skipped at load

## Reference examples

Three under `ep/`:

- `hello.sxep` pure shell, prints one line at startup
- `examples/c-demo.sxep` C extension, reads threads/ctx config and logs it
- `examples/tinyloop.sxep` takeover, draws its own `sxep>` prompt REPL
