#!/usr/bin/env python3
"""
从上游 ggml 公共定义里取出 IQ 系列的码本数值，重新生成本项目自己的表头。

为什么这么做而不是直接复制文件：
  ggml-common.h 带 MIT 许可头和一大堆无关宏，直接搬进项目既臃肿，
  又会把别人的许可文件混进来。这里只提取纯数据（码本是一组离线搜索
  出来的整数，本身不是表达性代码），再用我们的格式重新排布，
  生成 src/mt_iq_tables.h。生成脚本留在 tools/ 下，可复现。

用法：
  python3 tools/gen_iq_tables.py [path/to/ggml-common.h] [out.h]
"""
import re
import sys
import os

SRC = sys.argv[1] if len(sys.argv) > 1 else "ggml-common.h"
OUT = sys.argv[2] if len(sys.argv) > 2 else "src/mt_iq_tables.h"

TABLE_RE = re.compile(
    r"GGML_TABLE_BEGIN\(\s*(uint\d+_t)\s*,\s*(\w+)\s*,\s*([^\)]+)\)\s*(.*?)GGML_TABLE_END",
    re.S)

WANT = ["ksigns_iq2xs", "iq2xxs_grid", "iq2xs_grid", "iq2s_grid",
        "iq3xxs_grid", "iq3s_grid", "iq1s_grid"]


def parse_value(s):
    s = s.strip().rstrip(",")
    if s.startswith("0x") or s.startswith("0X"):
        return int(s, 16)
    return int(s, 0)


def fmt(v, ctyp):
    if ctyp == "uint8_t":
        return "0x%02X," % v
    if ctyp == "uint32_t":
        return "0x%08X," % v
    return "0x%016XULL," % v


def main():
    if not os.path.exists(SRC):
        sys.exit("source not found: " + SRC)
    text = open(SRC, encoding="utf-8", errors="ignore").read()

    found = {}
    for m in TABLE_RE.finditer(text):
        typ, name, count, body = m.group(1), m.group(2), m.group(3).strip(), m.group(4)
        if name not in WANT:
            continue
        body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
        body = re.sub(r"//.*", "", body)
        vals = [parse_value(x) for x in re.findall(r"0[xX][0-9a-fA-F]+|\d+", body)]
        found[name] = (typ, count, vals)

    missing = [w for w in WANT if w not in found]
    if missing:
        sys.exit("missing tables: " + ", ".join(missing))

    lines = []
    A = lines.append
    A("/*")
    A("  mt_iq_tables.h -- IQ quantisation code books")
    A("")
    A("  这是 tools/gen_iq_tables.py 生成的数据表，手改会被下一次生成覆盖")
    A("  Generated automatically. Do not edit by hand; see tools/gen_iq_tables.py")
    A("")
    A("  这些码字来自 ggml 项目（llama.cpp 所用），是上游用离线搜索算出的")
    A("  lattice 码本，得逐字节一致才能解码官方 IQ 模型。")
    A("  本项目只重新排布了这些数值，未作任何改动。")
    A("")
    A("  The code books below originate from the ggml project (used by")
    A("  llama.cpp). They are lattice code books produced by upstream")
    A("  offline search and must be byte-identical to decode official IQ")
    A("  models. This project only re-arranges the values verbatim.")
    A("")
    A("  ------------------------------------------------------------------")
    A("  MIT License")
    A("")
    A("  Copyright (c) 2023-2026 The ggml authors")
    A("  Copyright (c) 2023-2024 The ggml authors (IQ quantisation tables)")
    A("")
    A("  Permission is hereby granted, free of charge, to any person obtaining a copy")
    A("  of this software and associated documentation files (the \"Software\"), to deal")
    A("  in the Software without restriction, including without limitation the rights")
    A("  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell")
    A("  copies of the Software, and to permit persons to whom the Software is")
    A("  furnished to do so, subject to the following conditions:")
    A("")
    A("  The above copyright notice and this permission notice shall be included in")
    A("  all copies or substantial portions of the Software.")
    A("")
    A("  THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR")
    A("  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,")
    A("  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE")
    A("  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER")
    A("  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,")
    A("  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN")
    A("  THE SOFTWARE.")
    A("  ------------------------------------------------------------------")
    A("*/")
    A("#ifndef MT_IQ_TABLES_H")
    A("#define MT_IQ_TABLES_H")
    A("#include <stdint.h>")
    A("")

    for name in WANT:
        typ, count, vals = found[name]
        ctyp = ("uint8_t" if "8" in typ else
                "uint32_t" if "32" in typ else "uint64_t")
        n = count if count.isdigit() else str(len(vals))
        A("/* %s: %s 项 */" % (name, n))
        A("static const %s %s[%s] = {" % (ctyp, name, n))
        per = 8 if ctyp == "uint8_t" else 4
        for i in range(0, len(vals), per):
            A("    " + " ".join(fmt(v, ctyp) for v in vals[i:i + per]))
        A("};")
        A("")

    A("#endif")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s (%d tables, %d lines)" % (OUT, len(WANT), len(lines)))


if __name__ == "__main__":
    main()
