# prebuilt GPU libraries

These are x86_64 Linux shared libraries built from the same source in this tree.
They exist so `./build.sh -gpu` can still produce a runnable set when the local
machine has no OpenGL / Vulkan development headers.

> **Not shipped in this repository.** The `.so` files are not tracked here, so a
> fresh clone has only this README. `./build.sh -gpu` therefore needs the OpenGL /
> Vulkan / GLES development headers installed locally and rebuilds from `src/`.
> Drop your own builds into this directory (with the names below) if you want the
> copy-instead-of-build path.

- `libllm-smdx_gpu_gl.so`   OpenGL 4.3 compute, EGL pbuffer, no X11 window
- `libllm-smdx_gpu_gles.so` OpenGL ES 3.1 compute, EGL pbuffer
- `libllm-smdx_gpu_vulkan.so` Vulkan 1.1 compute, loads `libvulkan.so.1` at runtime

The build script only copies these when `uname -m` is `x86_64` and the OS is
Linux. On other architectures it requires native headers and rebuilds from
`src/`. At runtime the host loads `build/lib/libllm-smdx_gpu_*.so` with `dlopen`.
