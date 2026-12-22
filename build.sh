#!/bin/sh
# GPU

# Vulkan

# SPV

PROJECT="LLM-SMDX"
VERSION="$PROJECT"
set -eu
cd "$(dirname "$0")"
mkdir -p build build/lib

# 什么GPL，我还狗屁垃呢 
# 什么FHS，我还FUCKS呢
# NO claude

ESC=$(printf '\033')
G="${ESC}[1;42m"
BC="${ESC}[1;43m"
N="${ESC}[0m"
H="${ESC}[30m"
A="${ESC}[48;5;196m"
B="${ESC}[48;5;208m"
C="${ESC}[48;5;226m"
D="${ESC}[48;5;46m"
E="${ESC}[48;5;51m"
F="${ESC}[48;5;21m"
GG="${ESC}[48;5;129m"
FG_GREEN="${ESC}[1;32m"
FG_YELLOW="${ESC}[1;33m"
FG_CYAN="${ESC}[1;36m"
FG_MAGENTA="${ESC}[1;35m"
FG_DIM="${ESC}[2m"

if [ -z "${CC:-}" ]; then
    for c in clang gcc cc; do
        if command -v "$c" >/dev/null 2>&1; then
            CC="$c"
            break
        fi
    done
fi
if [ -n "${CC:-}" ] && command -v "$CC" >/dev/null 2>&1; then
    CC_VER=$($CC --version 2>/dev/null | head -n1 || true)
else
    CC_VER="no C compiler found"
fi
GCC_VER=$(command -v gcc >/dev/null 2>&1 && gcc --version 2>/dev/null | head -n1 || true)

printf '%s\n' "$G"
# 我震撼的说一件最震撼的事，676767，我把ASCLL修好了，原来的ASCLL第一行少了个空格，这个bug从mt-llm时期就在了
cat <<'BANNER'
 _     _     __  __      ____  __  __ ______  __
| |   | |   |  \/  |    / ___||  \/  |  _ \ \/ /
| |   | |   | |\/| |____\___ \| |\/| | | | \  / 
| |___| |___| |  | |_____|__) | |  | | |_| /  \ 
|_____|_____|_|  |_|    |____/|_|  |_|____/_/\_\
BANNER
printf '%s\n' "$BC"
printf '%s\n' '+-+-+-+-+-+-+-+-+'
printf '%s\n' '|L|L|M|-|S|M|D|X|'
printf '%s\n' '+-+-+-+-+-+-+-+-+'"$N"
echo "${A}$(uname -m)${N}"
echo "${B}$(uname -s)${N}"
echo "${C}${H}$(uname -r)${N}"
echo "${D}${H}$(uname -n)${N}"
echo "${E}${H}$(uname -a)${N}"
echo "${F}$(date '+%Y-%m-%d %H:%M:%S')${N}"
echo "${GG}CC: ${CC_VER}${GCC_VER:+ | GCC: $GCC_VER}${N}"
echo "${G}
${VERSION}
${PROJECT} 框架编译工具${N}"

die() {
    echo "error: $*" >&2
    exit 1
}

# python chicken
run_chicken() {
    echo "🍗🍗🍗🍗"
    
    mkdir -p chicken
    
    cat << 'EOF' > chicken/chicken_hell.py
import time
import random
import os
import sys

WIDTH = 60
HEIGHT = 60

try:
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        
        for _ in range(70):
            x = random.randint(0, WIDTH)
            y = random.randint(0, HEIGHT)
            
            chicken = random.choice(["🐔", "🐣", "🐥"])
            
            sys.stdout.write(f"\033[{y};{x*2}H{chicken}")
            
        sys.stdout.flush()
        
        time.sleep(0.1)
        
except KeyboardInterrupt:
    print("\n\n🥚→🐣→🐥→🐔→🍗")
    # chickenchickenchickenchickenchickenchickenchickenchickenchickenchickenchickenchickenchicken
EOF
    python chicken/chicken_hell.py
    exit 0
}

GPU=0
GPU_CHOICE=""
USE_GCC=0
while [ $# -gt 0 ]; do
    case "$1" in
        -gcc|--gcc)
            USE_GCC=1
            shift
            ;;
        -gpu|--gpu)
            GPU=1
            shift
            case "${1:-}" in
                1|2|3|4|5|0|gl|opengl|vulkan|vk|gles|opengl-es|cuda|all|cpu)
                    GPU_CHOICE="$1"; shift ;;
            esac
            ;;
        -chicken)
            run_chicken
            ;;

        -h|--help)
            cat <<HELP
usage: ./build.sh [-gcc] [-gpu [1|2|3|4|5|gl|vulkan|gles|cuda|all]]

  no flag : CPU only (stub GPU backend)
  -gcc    : build with gcc instead of clang/cc
  -gpu    : print <GPU后端选择> and build the selected backend as
            build/lib/libllm-smdx_gpu_*.so; the binaries load it with dlopen

  <GPU后端选择>
    1. OpenGL
    2. Vulkan
    3. OpenGL ES
    4. CUDA (NVIDIA toolkit required)
    5. 全部后端 (OpenGL default, all available .so built)

  ./build.sh -gpu 1     non-interactive selection
  ./build.sh -gpu 4     CUDA default
  ./build.sh -gpu 5     all available backends
  GPU_BACKEND=4 ./build.sh -gpu
HELP
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            echo "usage: ./build.sh [-gcc] [-gpu [1|2|3|4|5]]" >&2
            exit 2
            ;;
    esac
done

if [ "$USE_GCC" = 1 ]; then
    CC=gcc
fi

if [ "$GPU" = 0 ]; then
    echo "${A}<${VERSION}>如果需要GPU请加-gpu${N}"
fi

[ -n "${CC:-}" ] || die "no C compiler found"
command -v "$CC" >/dev/null 2>&1 || die "CC=$CC is not executable"

MACH=$(uname -m)
if [ "$MACH" = "aarch64" ] || [ "$MACH" = "arm64" ]; then
    if [ "${MT_NATIVE:-0}" = "1" ]; then
        ARCH_FLAGS="-mcpu=native"
        if ! printf '#if !defined(__ARM_FEATURE_DOTPROD)\n#error no\n#endif\nint x;\n' \
             | $CC $ARCH_FLAGS -x c -c - -o /dev/null 2>/dev/null; then
            echo "[build] -mcpu=native 没给出 dotprod，尝试 -march=armv8.2-a+dotprod"
            if grep -qw asimddp /proc/cpuinfo 2>/dev/null && \
               printf '#if !defined(__ARM_FEATURE_DOTPROD)\n#error no\n#endif\nint x;\n' \
               | $CC -march=armv8.2-a+dotprod -x c -c - -o /dev/null 2>/dev/null; then
                ARCH_FLAGS="-march=armv8.2-a+dotprod -mtune=native"
                echo "[build] 用 -march=armv8.2-a+dotprod（A76 及更新都支持 sdot）"
            fi
        fi
    else
        ARCH_FLAGS="-mtune=native"
    fi
else
    if [ "${MT_NATIVE:-0}" = "1" ]; then
        ARCH_FLAGS="-march=native"
    else
        ARCH_FLAGS="-mtune=native"
    fi
fi
CFLAGS="${CFLAGS:--O3 $ARCH_FLAGS -funroll-loops -std=gnu11 -Wall -Wextra -Wno-unused-parameter}"
LDFLAGS="${LDFLAGS:-}"

header_ok() {
    printf '#include <%s>\n' "$1" | $CC -E -x c - >/dev/null 2>&1
}

pick_backend() {
    if [ -n "$GPU_CHOICE" ]; then
        case "$GPU_CHOICE" in
            1|gl|opengl) echo gl ;;
            2|vulkan|vk) echo vulkan ;;
            3|gles|opengl-es) echo gles ;;
            4|cuda|cuda-nvidia) echo cuda ;;
            5|all) echo all ;;
            0|cpu) echo cpu ;;
        esac
        return
    fi
    if [ -n "${GPU_BACKEND:-}" ]; then
        case "$GPU_BACKEND" in
            1|gl|opengl) echo gl ;;
            2|vulkan|vk) echo vulkan ;;
            3|gles|opengl-es) echo gles ;;
            4|cuda|cuda-nvidia) echo cuda ;;
            5|all) echo all ;;
            0|cpu) echo cpu ;;
            *) echo gl ;;
        esac
        return
    fi
    if [ -t 0 ]; then
        printf '\n%b<GPU后端选择>%b\n' "$FG_GREEN" "$N" >&2
        printf '  %b1%b. %bOpenGL%b\n' "$FG_YELLOW" "$N" "$FG_CYAN" "$N" >&2
        printf '  %b2%b. %bVulkan%b\n' "$FG_YELLOW" "$N" "$FG_CYAN" "$N" >&2
        printf '  %b3%b. %bOpenGL ES%b\n' "$FG_YELLOW" "$N" "$FG_CYAN" "$N" >&2
        printf '  %b4%b. %bCUDA%b\n' "$FG_YELLOW" "$N" "$FG_CYAN" "$N" >&2
        printf '  %b5%b. %b全部后端%b\n' "$FG_YELLOW" "$N" "$FG_CYAN" "$N" >&2
        printf '   %b>>> %b' "$FG_GREEN" "$N" >&2
        read -r ans || ans=1
        [ -n "$ans" ] || ans=1
        case "$ans" in
            1|gl|opengl) echo gl ;;
            2|vulkan|vk) echo vulkan ;;
            3|gles|opengl-es) echo gles ;;
            4|cuda|cuda-nvidia) echo cuda ;;
            5|all) echo all ;;
            0|cpu) echo cpu ;;
            *) echo gl ;;
        esac
        return
    fi
    echo gl
}

if [ "$GPU" = 1 ]; then
    GPU_CHOICE=$(pick_backend)
    case "$GPU_CHOICE" in
        gl)     GPU_LIB="libllm-smdx_gpu_gl.so";     GPU_LABEL="OpenGL" ;;
        vulkan) GPU_LIB="libllm-smdx_gpu_vulkan.so"; GPU_LABEL="Vulkan" ;;
        gles)   GPU_LIB="libllm-smdx_gpu_gles.so";   GPU_LABEL="OpenGL ES" ;;
        cuda)   GPU_LIB="libllm-smdx_gpu_cuda.so";   GPU_LABEL="CUDA" ;;
        all)    GPU_LIB="libllm-smdx_gpu_gl.so";     GPU_LABEL="全部后端 / OpenGL 默认" ;;
        cpu)    GPU=0 ;;
    esac
    if [ "$GPU" = 1 ]; then
        printf '\n%b<GPU后端选择>%b %b%s%b\n' "$FG_GREEN" "$N" "$FG_MAGENTA" "$GPU_LABEL" "$N"
        printf '%b默认库:%b build/lib/%s\n' "$FG_DIM" "$N" "$GPU_LIB"
    fi
fi

if [ "$GPU" = 0 ]; then
    GPU_SRC="src/mt_gpu_stub.c"
    GPU_DEFS=""
    GPU_LIBS=""
    RPA=""
    EXPORT=""
else
    GPU_SRC="src/mt_gpu.c"
    GPU_DEFS="-DMT_GPU_LIBNAME=\"$GPU_LIB\""
    GPU_LIBS="-ldl"
    RPA='-Wl,-rpath,$ORIGIN/lib'
    EXPORT='-Wl,--export-dynamic'
fi

PREBUILT_OK=0
if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
    PREBUILT_OK=1
fi

NVCC_BIN="${NVCC:-}"
if [ -z "$NVCC_BIN" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        NVCC_BIN=$(command -v nvcc)
    elif [ -x /usr/local/cuda/bin/nvcc ]; then
        NVCC_BIN=/usr/local/cuda/bin/nvcc
    fi
fi
CUDA_OK=0
if [ -n "$NVCC_BIN" ] && [ -x "$NVCC_BIN" ]; then
    CUDA_OK=1
fi
if [ -z "${CUDA_HOME:-}" ] && [ -n "$NVCC_BIN" ]; then
    CUDA_HOME=$(dirname "$(dirname "$NVCC_BIN")")
fi
CUDA_ARCH="${CUDA_ARCH:--arch=sm_50}"
CUDA_LDFLAGS=""
if [ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME/lib64" ]; then
    CUDA_LDFLAGS="-L$CUDA_HOME/lib64 -Wl,-rpath,$CUDA_HOME/lib64"
elif [ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME/lib" ]; then
    CUDA_LDFLAGS="-L$CUDA_HOME/lib -Wl,-rpath,$CUDA_HOME/lib"
fi

if [ "$GPU" = 1 ] && [ "$GPU_CHOICE" = cuda ] && [ "$CUDA_OK" = 0 ]; then
    die "CUDA backend requested, but nvcc was not found. CUDA needs NVIDIA's toolkit and an NVIDIA GPU; Mali/Adreno Android cannot run CUDA."
fi

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT INT TERM

rm -f build/lib/libllm-smdx_gpu_*.so

if [ "$GPU" = 1 ]; then
    if header_ok GL/gl.h && header_ok GL/glext.h && header_ok EGL/egl.h; then
        echo "[gpu] building libllm-smdx_gpu_gl.so"
        $CC $CFLAGS -fPIC -shared -Isrc src/mt_gpu_gl.c \
            -o build/lib/libllm-smdx_gpu_gl.so -lGL -lEGL -ldl -lm $LDFLAGS \
            || die "failed to build libllm-smdx_gpu_gl.so"
    elif [ "$PREBUILT_OK" = 1 ] && [ -f prebuilt/libllm-smdx_gpu_gl.so ]; then
        echo "[gpu] OpenGL headers missing, copying prebuilt libllm-smdx_gpu_gl.so"
        cp prebuilt/libllm-smdx_gpu_gl.so build/lib/libllm-smdx_gpu_gl.so
    else
        if [ "$GPU_CHOICE" = gl ] || [ "$GPU_CHOICE" = all ]; then
            die "OpenGL headers and prebuilt lib are missing"
        fi
        echo "[gpu] OpenGL headers missing, skip"
    fi

    if header_ok GLES3/gl31.h && header_ok EGL/egl.h; then
        echo "[gpu] building libllm-smdx_gpu_gles.so"
        $CC $CFLAGS -fPIC -shared -Isrc -DMT_GL_ES src/mt_gpu_gl.c \
            -o build/lib/libllm-smdx_gpu_gles.so -lGLESv2 -lEGL -ldl -lm $LDFLAGS \
            || die "failed to build libllm-smdx_gpu_gles.so"
    elif [ "$PREBUILT_OK" = 1 ] && [ -f prebuilt/libllm-smdx_gpu_gles.so ]; then
        echo "[gpu] OpenGL ES headers missing, copying prebuilt libllm-smdx_gpu_gles.so"
        cp prebuilt/libllm-smdx_gpu_gles.so build/lib/libllm-smdx_gpu_gles.so
    else
        if [ "$GPU_CHOICE" = gles ]; then
            die "OpenGL ES headers and prebuilt lib are missing"
        fi
        echo "[gpu] OpenGL ES headers missing, skip"
    fi

    if header_ok vulkan/vulkan.h; then
        echo "[gpu] building libllm-smdx_gpu_vulkan.so"
        $CC $CFLAGS -fPIC -shared -Isrc src/mt_gpu_vk.c src/mt_vk11.c \
            -o build/lib/libllm-smdx_gpu_vulkan.so -ldl -lm $LDFLAGS \
            || die "failed to build libllm-smdx_gpu_vulkan.so"
    elif [ "$PREBUILT_OK" = 1 ] && [ -f prebuilt/libllm-smdx_gpu_vulkan.so ]; then
        echo "[gpu] vulkan/vulkan.h missing, copying prebuilt libllm-smdx_gpu_vulkan.so"
        cp prebuilt/libllm-smdx_gpu_vulkan.so build/lib/libllm-smdx_gpu_vulkan.so
    else
        if [ "$GPU_CHOICE" = vulkan ]; then
            die "Vulkan build requested, but vulkan/vulkan.h and prebuilt lib are missing"
        fi
        echo "[gpu] vulkan/vulkan.h missing, skip libllm-smdx_gpu_vulkan.so"
    fi

    if [ "$CUDA_OK" = 1 ]; then
        echo "[gpu] building libllm-smdx_gpu_cuda.so"
        if ! "$NVCC_BIN" -O3 -std=c++14 -shared -Xcompiler -fPIC -Isrc                 $CUDA_ARCH src/mt_gpu_cuda.cu                 -o build/lib/libllm-smdx_gpu_cuda.so -lcudart -lm $CUDA_LDFLAGS; then
            rm -f build/lib/libllm-smdx_gpu_cuda.so
            if [ "$GPU_CHOICE" = cuda ]; then
                die "CUDA backend build failed"
            fi
            echo "[gpu] CUDA build failed, skip libllm-smdx_gpu_cuda.so"
        fi
    else
        if [ "$GPU_CHOICE" = cuda ]; then
            die "CUDA backend requested, but nvcc was not found. CUDA needs NVIDIA's toolkit and an NVIDIA GPU; Mali/Adreno Android cannot run CUDA."
        fi
        echo "[gpu] nvcc not found, skip libllm-smdx_gpu_cuda.so"
    fi

    [ -f "build/lib/$GPU_LIB" ] || die "selected GPU library not built: $GPU_LIB"
fi

IMG_CFLAGS=""
IMG_LIBS=""
if pkg-config --exists libpng 2>/dev/null; then
    IMG_CFLAGS="$IMG_CFLAGS -DMT_USE_PNG"
    IMG_LIBS="$IMG_LIBS $(pkg-config --libs libpng)"
elif pkg-config --exists libpng16 2>/dev/null; then
    IMG_CFLAGS="$IMG_CFLAGS -DMT_USE_PNG"
    IMG_LIBS="$IMG_LIBS $(pkg-config --libs libpng16)"
elif header_ok png.h; then
    IMG_CFLAGS="$IMG_CFLAGS -DMT_USE_PNG"
    IMG_LIBS="$IMG_LIBS -lpng16 -lz"
fi
if pkg-config --exists libjpeg 2>/dev/null; then
    IMG_CFLAGS="$IMG_CFLAGS -DMT_USE_JPEG"
    IMG_LIBS="$IMG_LIBS $(pkg-config --libs libjpeg)"
elif header_ok jpeglib.h; then
    IMG_CFLAGS="$IMG_CFLAGS -DMT_USE_JPEG"
    IMG_LIBS="$IMG_LIBS -ljpeg"
fi

COMMON_SRCS="src/mt_gguf.c src/mt_quant.c src/mt_ref.c src/mt_forward.c src/mt_kv.c \
    src/mt_sampler.c src/mt_bpe.c src/mt_neon.c src/mt_family.c src/mt_log.c \
    src/mt_mtmd.c src/mt_json.c src/mt_npu.c src/mt_nnapi.c \
    src/mt_simd_x86.c src/mt_dx.c src/mt_quantize.c src/mt_ccr.c $GPU_SRC"
CLI_SRCS="src/mt_cli_args.c src/mt_cli_shell.c src/mt_llm_cli.c src/mt_cli_http.c src/mt_ep.c src/mt_zip.c"
EXTRA_SRCS="src/mt_http.c src/mt_prefix.c src/mt_cekv.c src/mt_idsm.c src/mt_completion.c src/mt_mtmd_tool.c \
    src/mt_weight.c src/mt_ccr_tool.c \
    src/mt_npu_test.c src/mt_vision.c src/mt_image.c src/mt_mm_tool.c"
if [ "$GPU" = 1 ]; then
    GPU_CHECK_SRC="src/mt_gpu_check_gpu.c"
else
    GPU_CHECK_SRC="src/mt_gpu_check.c"
fi
EXTRA_SRCS="$EXTRA_SRCS $GPU_CHECK_SRC"
ALL_SRCS="$COMMON_SRCS $CLI_SRCS $EXTRA_SRCS"

OBJDIR=build/obj
mkdir -p "$OBJDIR"
obj_of() { echo "$OBJDIR/$(basename "$1" .c).o"; }

JOBS="${JOBS:-4}"
case "$JOBS" in ''|*[!0-9]*) JOBS=4 ;; esac
[ "$JOBS" -ge 1 ] 2>/dev/null || JOBS=1
[ "$JOBS" -le 16 ] 2>/dev/null || JOBS=16

OBJ_CFLAGS="$CFLAGS $GPU_DEFS $IMG_CFLAGS -Isrc"
FLAGS_SIG="$CC|$CC_VER|$CFLAGS|$GPU_SRC|$GPU_DEFS|$IMG_CFLAGS"
FLAGS_FILE="$OBJDIR/.flags"
if [ ! -f "$FLAGS_FILE" ] || [ "$(cat "$FLAGS_FILE")" != "$FLAGS_SIG" ]; then
    rm -f "$OBJDIR"/*.o
    printf '%s\n' "$FLAGS_SIG" > "$FLAGS_FILE"
fi

HDR_NEWEST=""
for h in src/*.h; do
    [ -e "$h" ] || continue
    if [ -z "$HDR_NEWEST" ] || [ "$h" -nt "$HDR_NEWEST" ]; then HDR_NEWEST="$h"; fi
done
BUILD_SRCS=""
REUSE=0
for src in $ALL_SRCS; do
    obj=$(obj_of "$src")
    if [ -f "$obj" ] && [ "$obj" -nt "$src" ] && \
       { [ -z "$HDR_NEWEST" ] || [ "$obj" -nt "$HDR_NEWEST" ]; }; then
        REUSE=$((REUSE+1))
    else
        BUILD_SRCS="$BUILD_SRCS $src"
    fi
done
rm -f "$tmpdir/fail"
: > "$tmpdir/fail"
echo "[build] $(echo $BUILD_SRCS | wc -w) objects to compile, $REUSE reused, -j$JOBS"
[ "${MT_NATIVE:-0}" = "1" ] || echo "[build] portable build (-mtune=native); MT_NATIVE=1 for -march=native"

n=0
for src in $BUILD_SRCS; do
    obj=$(obj_of "$src")
    log="$tmpdir/$(basename "$obj").log"
    (
        if ! $CC $OBJ_CFLAGS -c "$src" -o "$obj" >"$log" 2>&1; then
            echo "$src" >> "$tmpdir/fail"
        fi
    ) &
    n=$((n+1))
    if [ "$n" -ge "$JOBS" ]; then
        wait
        n=0
    fi
done
wait
if [ -s "$tmpdir/fail" ]; then
    while IFS= read -r src; do
        echo "failed: $src" >&2
        tail -n 30 "$tmpdir/$(basename "$(obj_of "$src")").log" >&2 || true
    done < "$tmpdir/fail"
    die "compile failed"
fi

NWARN=0
for src in $BUILD_SRCS; do
    log="$tmpdir/$(basename "$(obj_of "$src")").log"
    if [ -s "$log" ]; then
        c=$(grep -c "warning:" "$log" 2>/dev/null || true)
        NWARN=$((NWARN + ${c:-0}))
        if [ "${MT_WARN:-0}" = "1" ]; then cat "$log" >&2; fi
    fi
done
if [ "$NWARN" -gt 0 ]; then
    echo "[build] $NWARN compiler warning(s); MT_WARN=1 ./build.sh to print them" >&2
fi

objs_of() {
    for src in $1; do printf '%s ' "$(obj_of "$src")"; done
}
COMMON_OBJS=$(objs_of "$COMMON_SRCS")
CLI_OBJS=$(objs_of "$CLI_SRCS")

$CC $COMMON_OBJS $CLI_OBJS $(obj_of src/mt_cekv.c) $(obj_of src/mt_idsm.c) $(obj_of src/mt_vision.c) $(obj_of src/mt_image.c) \
    -o build/llm-smdx-cli -lm -pthread -ldl $GPU_LIBS $RPA $EXPORT $IMG_LIBS $LDFLAGS \
    || die "failed to build LLM-SMDX"

$CC $COMMON_OBJS $(obj_of src/mt_http.c) $(obj_of src/mt_prefix.c) $(obj_of src/mt_cekv.c) $(obj_of src/mt_idsm.c) -o build/llm-smdx-http \
    -lm -pthread -ldl $GPU_LIBS $RPA $EXPORT $LDFLAGS || die "failed to build llm-smdx-http"

$CC $COMMON_OBJS $(obj_of src/mt_completion.c) $(obj_of src/mt_cekv.c) $(obj_of src/mt_idsm.c) -o build/llm-smdx-completion \
    -lm -pthread -ldl $GPU_LIBS $RPA $EXPORT $LDFLAGS || die "failed to build llm-smdx-completion"

MTMD_OBJS="$(obj_of src/mt_mtmd_tool.c) $(obj_of src/mt_mtmd.c) $(obj_of src/mt_gguf.c) $(obj_of src/mt_quant.c) $(obj_of src/mt_quantize.c) $(obj_of src/mt_log.c) $(obj_of src/mt_dx.c) $(obj_of src/mt_simd_x86.c)"
$CC $MTMD_OBJS -o build/llm-smdx-mtmd -lm $LDFLAGS >/dev/null 2>&1 \
    || die "failed to build llm-smdx-mtmd"

WEIGHT_OBJS="$(obj_of src/mt_weight.c) $(obj_of src/mt_mtmd.c) $(obj_of src/mt_gguf.c) $(obj_of src/mt_quant.c) $(obj_of src/mt_quantize.c) $(obj_of src/mt_log.c) $(obj_of src/mt_dx.c) $(obj_of src/mt_simd_x86.c)"
$CC $WEIGHT_OBJS -o build/llm-smdx-weight -lm $LDFLAGS \
    >/dev/null 2>&1 || die "failed to build llm-smdx-weight"

if [ "$GPU" = 1 ]; then
    $CC $COMMON_OBJS $(obj_of "$GPU_CHECK_SRC") \
        -o build/llm-smdx-gpu -lm -pthread -ldl $GPU_LIBS $RPA $EXPORT $LDFLAGS \
        || die "failed to build llm-smdx-gpu"
else
    $CC $(obj_of "$GPU_CHECK_SRC") -o build/llm-smdx-gpu $LDFLAGS \
        >/dev/null 2>&1 || die "failed to build llm-smdx-gpu"
fi

$CC $(obj_of src/mt_npu_test.c) $(obj_of src/mt_npu.c) $(obj_of src/mt_nnapi.c) \
    -o build/llm-smdx-npu -ldl $LDFLAGS >/dev/null 2>&1 || die "failed to build llm-smdx-npu"

$CC $COMMON_OBJS $(obj_of src/mt_vision.c) $(obj_of src/mt_image.c) $(obj_of src/mt_mm_tool.c) \
    -o build/llm-smdx-mm -lm -pthread -ldl $GPU_LIBS $RPA $EXPORT $IMG_LIBS $LDFLAGS \
    || die "failed to build llm-smdx-mm"

MODEL_SSL_LIBS=""
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists openssl 2>/dev/null; then
    MODEL_SSL_LIBS="$(pkg-config --libs openssl)"
elif $CC -x c -o /dev/null - -lssl -lcrypto >/dev/null 2>&1 <<'EOF'
#include <openssl/ssl.h>
int main(void){ return SSL_CTX_new(TLS_client_method()) ? 0 : 1; }
EOF
then
    MODEL_SSL_LIBS="-lssl -lcrypto"
fi
if [ -n "$MODEL_SSL_LIBS" ]; then
    if $CC -O2 -std=gnu11 -Isrc src/mt_model.c -o build/llm-smdx-model \
        $MODEL_SSL_LIBS -pthread $LDFLAGS >/dev/null 2>&1; then
        echo ""
    else
        echo "  llm-smdx-model: build failed (openssl headers/libs)" >&2
    fi
else
    echo "  llm-smdx-model: skipped (openssl not found)" >&2
fi

$CC $(obj_of src/mt_ccr_tool.c) $(obj_of src/mt_ccr.c) $(obj_of src/mt_json.c) \
    -o build/llm-smdx-ccr $LDFLAGS || die "failed to build llm-smdx-ccr"

if [ ! -f build/ccr.json ]; then
    cat > build/ccr.json <<'CCREOF'
{
  "Rr": "OFF",
  "Rrffn": "OFF",
  "Rw": "OFF",
  "Rq": "OFF",
  "Rk": "OFF",
  "Rc": "OFF"
}
CCREOF
fi

echo "${A}build OK${N}"