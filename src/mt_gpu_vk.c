/* Vulkan */

#include "mt_gpu_backend.h"
#include "mt_vk11.h"
#include "mt_log.h"

#include "matvec_q4k_spv.h"

static int vk_init(void){
    if(!mt_vk11_probe()){
        MT_LOG("[VK] no Vulkan instance/device\n");
        return 0;
    }
    if(!mt_vk11_init()){
        MT_LOG("[VK] device init failed\n");
        return 0;
    }
    if(!mt_vk11_q4k_init((const uint32_t*)matvec_q4k_spv, (size_t)matvec_q4k_spv_len)){
        MT_LOG("[VK] Q4_K pipeline failed\n");
        return 0;
    }
    return 1;
}

const mt_gpu_backend_ops_t mt_gpu_backend_ops = {
    .name = "Vulkan",
    .abi_version = MT_GPU_BACKEND_ABI,
    .probe = mt_vk11_probe,
    .init = vk_init,
    .shutdown = mt_vk11_shutdown,
    .alloc_bytes = mt_vk11_alloc_bytes,
    .write_bytes = mt_vk11_write_bytes,
    .read_host = mt_vk11_read_host,
    .q4k_matvec = mt_vk11_q4k_matvec,
    .stats = NULL,
};
