/* Vulkan */

/* SPV */

#include "mt_vk11.h"
#include "mt_log.h"
#include "mt_quant.h"
/* 啊啊啊啊啊啊 */
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

#include "matvec_spv.h"
#include "attention_spv.h"

 
static void *g_libvulkan;
static PFN_vkGetInstanceProcAddr g_gipa;

#define VKFN(name) static PFN_##name vk_##name
VKFN(vkCreateInstance);
VKFN(vkEnumeratePhysicalDevices);
VKFN(vkGetPhysicalDeviceProperties);
VKFN(vkGetPhysicalDeviceMemoryProperties);
VKFN(vkGetPhysicalDeviceQueueFamilyProperties);
VKFN(vkCreateDevice);
VKFN(vkGetDeviceProcAddr);
VKFN(vkGetDeviceQueue);
VKFN(vkCreateBuffer);
VKFN(vkAllocateMemory);
VKFN(vkBindBufferMemory);
VKFN(vkMapMemory);
VKFN(vkUnmapMemory);
VKFN(vkCreateShaderModule);
VKFN(vkCreateDescriptorSetLayout);
VKFN(vkCreatePipelineLayout);
VKFN(vkCreateComputePipelines);
VKFN(vkCreateDescriptorPool);
VKFN(vkAllocateDescriptorSets);
VKFN(vkUpdateDescriptorSets);
VKFN(vkCreateCommandPool);
VKFN(vkAllocateCommandBuffers);
VKFN(vkBeginCommandBuffer);
VKFN(vkCmdBindPipeline);
VKFN(vkCmdBindDescriptorSets);
VKFN(vkCmdPushConstants);
VKFN(vkCmdDispatch);
VKFN(vkCmdCopyBuffer);
VKFN(vkCmdPipelineBarrier);
VKFN(vkEndCommandBuffer);
VKFN(vkQueueSubmit);
VKFN(vkQueueWaitIdle);
VKFN(vkCreateFence);
VKFN(vkWaitForFences);
VKFN(vkResetFences);
VKFN(vkDestroyFence);
VKFN(vkDestroyBuffer);
VKFN(vkFreeMemory);
VKFN(vkDestroyShaderModule);
VKFN(vkDestroyPipeline);
VKFN(vkDestroyPipelineLayout);
VKFN(vkDestroyDescriptorSetLayout);
VKFN(vkDestroyDescriptorPool);
VKFN(vkDestroyCommandPool);
VKFN(vkDestroyDevice);
VKFN(vkDestroyInstance);
VKFN(vkDeviceWaitIdle);
VKFN(vkCmdResetQueryPool);
VKFN(vkCmdWriteTimestamp);
VKFN(vkGetQueryPoolResults);
VKFN(vkCreateQueryPool);
VKFN(vkDestroyQueryPool);
VKFN(vkGetBufferMemoryRequirements);
VKFN(vkFreeCommandBuffers);
#undef VKFN

 
#define MT_WG_SIZE 64
#define MT_MAX_BUFS 1024

typedef struct {
    VkBuffer        buf;
    VkDeviceMemory  mem;
    VkDeviceSize    size;
    int             device_local;
    void           *mapped;
} mt_buffer;

static VkInstance        g_inst;
static VkPhysicalDevice  g_phys;
static VkDevice          g_dev;
static VkQueue           g_queue;
static uint32_t          g_qfamily;
static VkCommandPool     g_cmd_pool;
static VkDescriptorPool  g_desc_pool;
#define MT_STAGE_POOL_SIZE 16
#define MT_STAGE_SIZE (64*1024)    
typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *mapped;
} mt_stage;
 

#define MT_DESC_POOL_SIZE 64
 

static VkDescriptorSetLayout g_dsl_mv;
static VkDescriptorSetLayout g_dsl_attn;
static VkPipelineLayout  g_pl_mv;
static VkPipelineLayout  g_pl_attn;
static VkPipeline        g_pipe_mv;
static VkPipeline        g_pipe_attn;
static VkPipelineLayout  g_pl_q4k;
static VkPipeline        g_pipe_q4k;
static VkPipelineLayout  g_pl_q3k, g_pl_q5k, g_pl_q6k;
static VkPipeline        g_pipe_q3k, g_pipe_q5k, g_pipe_q6k;
static VkQueryPool       g_qpool;
static float             g_ts_period;
static uint32_t          g_max_wg;
static mt_buffer         g_bufs[MT_MAX_BUFS];
static uint32_t          g_nbufs;

 
static uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags want){
    VkPhysicalDeviceMemoryProperties mp;
    vk_vkGetPhysicalDeviceMemoryProperties(g_phys,&mp);
    for(uint32_t i=0;i<mp.memoryTypeCount;i++)
        if((type_bits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&want)==want)
            return i;
    return UINT32_MAX;
}

static int buf_create(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags props, mt_buffer *b){
    VkBufferCreateInfo bci={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size=size,.usage=usage,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    if(!vk_vkCreateBuffer) return -1;
    if(vk_vkCreateBuffer(g_dev,&bci,NULL,&b->buf)!=VK_SUCCESS)return -1;
    if(!vk_vkGetBufferMemoryRequirements || !vk_vkAllocateMemory || !vk_vkBindBufferMemory){
        vk_vkDestroyBuffer(g_dev,b->buf,NULL); b->buf=VK_NULL_HANDLE; return -4;
    }
    VkMemoryRequirements req; vk_vkGetBufferMemoryRequirements(g_dev,b->buf,&req);
    uint32_t mt=find_mem_type(req.memoryTypeBits,props);
    if(mt==UINT32_MAX)return -2;
    VkMemoryAllocateInfo mai={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize=req.size,.memoryTypeIndex=mt};
    if(vk_vkAllocateMemory(g_dev,&mai,NULL,&b->mem)!=VK_SUCCESS)return -3;
    if(vk_vkBindBufferMemory(g_dev,b->buf,b->mem,0)!=VK_SUCCESS){
        vk_vkFreeMemory(g_dev,b->mem,NULL); vk_vkDestroyBuffer(g_dev,b->buf,NULL); memset(b,0,sizeof(*b)); return -5;
    }
    b->size=size;
    b->device_local=(props&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?1:0;
    return 0;
}

static void buf_destroy(mt_buffer *b){
    if(b->mapped)vk_vkUnmapMemory(g_dev,b->mem);
    if(b->buf)vk_vkDestroyBuffer(g_dev,b->buf,NULL);
    if(b->mem)vk_vkFreeMemory(g_dev,b->mem,NULL);
    memset(b,0,sizeof(*b));
}

static int buf_register(mt_buffer *b,uint32_t *idx){
    if(g_nbufs>=MT_MAX_BUFS)return -1;
    *idx=g_nbufs;
    g_bufs[g_nbufs++]=*b;
    return 0;
}

static int submit_wait(VkCommandBuffer *out_cb){
    VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool=g_cmd_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    VkCommandBuffer cb;
    if(vk_vkAllocateCommandBuffers(g_dev,&ai,&cb)!=VK_SUCCESS)return -1;
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk_vkBeginCommandBuffer(cb,&bi);
    *out_cb=cb;
    return 0;
}

static int end_submit(VkCommandBuffer cb){
    vk_vkEndCommandBuffer(cb);
    VkFenceCreateInfo fci={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f; if(vk_vkCreateFence(g_dev,&fci,NULL,&f)!=VK_SUCCESS)return -1;
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount=1,.pCommandBuffers=&cb};
    vk_vkQueueSubmit(g_queue,1,&si,f);
    vk_vkWaitForFences(g_dev,1,&f,VK_TRUE,UINT64_MAX);
    vk_vkDestroyFence(g_dev,f,NULL);
    vk_vkFreeCommandBuffers(g_dev,g_cmd_pool,1,&cb);
    return 0;
}

 
int mt_vk11_probe(void){
    g_libvulkan=dlopen("libvulkan.so",RTLD_NOW|RTLD_LOCAL);
    if(!g_libvulkan)g_libvulkan=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
    if(!g_libvulkan)return 0;
    g_gipa=(PFN_vkGetInstanceProcAddr)dlsym(g_libvulkan,"vkGetInstanceProcAddr");
    if(!g_gipa)return 0;

    PFN_vkEnumerateInstanceVersion pfn_ver=
        (PFN_vkEnumerateInstanceVersion)g_gipa(NULL,"vkEnumerateInstanceVersion");
    if(pfn_ver){
        uint32_t v=0; pfn_ver(&v);
        if(v<VK_API_VERSION_1_1)return 0;
    }
    vk_vkCreateInstance=(PFN_vkCreateInstance)g_gipa(NULL,"vkCreateInstance");
    if(!vk_vkCreateInstance)return 0;
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName="llm-smdx-vulkan1",.apiVersion=VK_API_VERSION_1_1};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo=&app};
    if(vk_vkCreateInstance(&ci,NULL,&g_inst)!=VK_SUCCESS)return 0;

    vk_vkEnumeratePhysicalDevices=(PFN_vkEnumeratePhysicalDevices)
        g_gipa(g_inst,"vkEnumeratePhysicalDevices");
    vk_vkGetPhysicalDeviceProperties=(PFN_vkGetPhysicalDeviceProperties)
        g_gipa(g_inst,"vkGetPhysicalDeviceProperties");
    vk_vkGetPhysicalDeviceMemoryProperties=(PFN_vkGetPhysicalDeviceMemoryProperties)
        g_gipa(g_inst,"vkGetPhysicalDeviceMemoryProperties");
    vk_vkGetPhysicalDeviceQueueFamilyProperties=(PFN_vkGetPhysicalDeviceQueueFamilyProperties)
        g_gipa(g_inst,"vkGetPhysicalDeviceQueueFamilyProperties");
    vk_vkCreateDevice=(PFN_vkCreateDevice)g_gipa(g_inst,"vkCreateDevice");
    vk_vkGetDeviceProcAddr=(PFN_vkGetDeviceProcAddr)g_gipa(g_inst,"vkGetDeviceProcAddr");

    uint32_t n=1;
    if(vk_vkEnumeratePhysicalDevices(g_inst,&n,&g_phys)!=VK_SUCCESS||n==0)return 0;
    return 1;
}

static int load_device_fns(void){
    if(!vk_vkGetDeviceProcAddr)return 0;
    PFN_vkGetDeviceProcAddr gdpa=(PFN_vkGetDeviceProcAddr)g_gipa(g_inst,"vkGetDeviceProcAddr");
    if(!gdpa){MT_LOG("[VK] vkGetDeviceProcAddr is NULL\n");return 0;}
#define LD(name) do { vk_##name=(PFN_##name)gdpa(g_dev,#name); if(!vk_##name){ vk_##name=(PFN_##name)g_gipa(g_inst,#name); if(!vk_##name){ MT_LOG("[VK] missing device fn (GDPA+GIPA): %s\n",#name); return 0; } MT_LOG("[VK] GIPA fallback: %s\n",#name); } } while(0)
    LD(vkGetDeviceQueue); LD(vkCreateBuffer); LD(vkAllocateMemory);
    LD(vkBindBufferMemory); LD(vkMapMemory); LD(vkUnmapMemory);
    LD(vkCreateShaderModule); LD(vkCreateDescriptorSetLayout);
    LD(vkCreatePipelineLayout); LD(vkCreateComputePipelines);
    LD(vkCreateDescriptorPool); LD(vkAllocateDescriptorSets);
    LD(vkUpdateDescriptorSets); LD(vkCreateCommandPool);
    LD(vkAllocateCommandBuffers); LD(vkBeginCommandBuffer);
    LD(vkCmdBindPipeline); LD(vkCmdBindDescriptorSets);
    LD(vkCmdPushConstants); LD(vkCmdDispatch); LD(vkCmdCopyBuffer);
    LD(vkCmdPipelineBarrier); LD(vkEndCommandBuffer);
    LD(vkQueueSubmit); LD(vkQueueWaitIdle);
    LD(vkCreateFence); LD(vkWaitForFences); LD(vkResetFences); LD(vkDestroyFence);
    LD(vkDestroyBuffer); LD(vkFreeMemory); LD(vkDestroyShaderModule);
    LD(vkDestroyPipeline); LD(vkDestroyPipelineLayout);
    LD(vkDestroyDescriptorSetLayout); LD(vkDestroyDescriptorPool);
    LD(vkDestroyCommandPool); LD(vkDestroyDevice); LD(vkDestroyInstance);
    LD(vkDeviceWaitIdle);
    LD(vkGetBufferMemoryRequirements); LD(vkFreeCommandBuffers);
    LD(vkCmdResetQueryPool); LD(vkCmdWriteTimestamp);
    LD(vkGetQueryPoolResults); LD(vkCreateQueryPool); LD(vkDestroyQueryPool);
#undef LD
    return 1;
}

static VkShaderModule make_shader(const unsigned char *spv,size_t len){
    VkShaderModuleCreateInfo sci={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize=len,.pCode=(const uint32_t*)spv};
    VkShaderModule m;
    if(vk_vkCreateShaderModule(g_dev,&sci,NULL,&m)!=VK_SUCCESS)return VK_NULL_HANDLE;
    return m;
}

static int make_layouts(void){
    VkDescriptorSetLayoutBinding mv[3];
    for(int i=0;i<3;i++){
        mv[i].binding=i; mv[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        mv[i].descriptorCount=1; mv[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=3,.pBindings=mv};
    if(vk_vkCreateDescriptorSetLayout(g_dev,&dli,NULL,&g_dsl_mv)!=VK_SUCCESS)return 0;

    VkPushConstantRange pcr={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.size=8};
    VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&g_dsl_mv,
        .pushConstantRangeCount=1,.pPushConstantRanges=&pcr};
    if(vk_vkCreatePipelineLayout(g_dev,&pli,NULL,&g_pl_mv)!=VK_SUCCESS)return 0;

    VkDescriptorSetLayoutBinding at[4];
    for(int i=0;i<4;i++){
        at[i].binding=i; at[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        at[i].descriptorCount=1; at[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli2={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=4,.pBindings=at};
    if(vk_vkCreateDescriptorSetLayout(g_dev,&dli2,NULL,&g_dsl_attn)!=VK_SUCCESS)return 0;

    VkPushConstantRange pcr2={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.size=12};
    VkPipelineLayoutCreateInfo pli2={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&g_dsl_attn,
        .pushConstantRangeCount=1,.pPushConstantRanges=&pcr2};
    if(vk_vkCreatePipelineLayout(g_dev,&pli2,NULL,&g_pl_attn)!=VK_SUCCESS)return 0;
    return 1;
}

static int make_pipelines(void){
    VkShaderModule m_mv=make_shader(matvec_spv,matvec_spv_len);
    VkShaderModule m_at=make_shader(attention_spv,attention_spv_len);
    if(!m_mv||!m_at)return 0;

    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m_mv,.pName="main"},
        .layout=g_pl_mv};
    if(vk_vkCreateComputePipelines(g_dev,VK_NULL_HANDLE,1,&ci,NULL,&g_pipe_mv)!=VK_SUCCESS)return 0;

    VkComputePipelineCreateInfo ci2=ci;
    ci2.stage.module=m_at; ci2.layout=g_pl_attn;
    VkResult r2=vk_vkCreateComputePipelines(g_dev,VK_NULL_HANDLE,1,&ci2,NULL,&g_pipe_attn);
    if(r2!=VK_SUCCESS){
        MT_LOG("[VK] attention pipeline failed (VkResult=%d), matvec only\n",(int)r2);
        g_pipe_attn=VK_NULL_HANDLE;
    }

    vk_vkDestroyShaderModule(g_dev,m_mv,NULL);
    if(m_at)vk_vkDestroyShaderModule(g_dev,m_at,NULL);
    return 1;
}

int mt_vk11_init(void){
     

    if(!g_phys){
        if(!mt_vk11_probe()) return 0;
    }
    VkPhysicalDeviceProperties props;
    vk_vkGetPhysicalDeviceProperties(g_phys,&props);
    g_max_wg=props.limits.maxComputeWorkGroupSize[0];
    MT_LOG("[VK] device=%s api=%u.%u.%u maxWG=%u maxInvoc=%u sharedMem=%u\n",props.deviceName,
           VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion),g_max_wg,props.limits.maxComputeWorkGroupInvocations,(unsigned)props.limits.maxComputeSharedMemorySize);

    uint32_t qn=0;
    vk_vkGetPhysicalDeviceQueueFamilyProperties(g_phys,&qn,NULL);
    VkQueueFamilyProperties *qp=calloc(qn,sizeof(*qp));
    vk_vkGetPhysicalDeviceQueueFamilyProperties(g_phys,&qn,qp);
    g_qfamily=UINT32_MAX;
    for(uint32_t i=0;i<qn;i++)
        if(qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){g_qfamily=i;break;}
    free(qp);
    if(g_qfamily==UINT32_MAX)return 0;

    float prio=1.0f;
    VkDeviceQueueCreateInfo qci={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex=g_qfamily,.queueCount=1,.pQueuePriorities=&prio};
    VkDeviceCreateInfo dci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount=1,.pQueueCreateInfos=&qci};
    if(vk_vkCreateDevice(g_phys,&dci,NULL,&g_dev)!=VK_SUCCESS){
        MT_LOG("[VK] createDevice failed\n"); return 0;
    }
    if(!load_device_fns()){
        MT_LOG("[VK] load_device_fns failed\n"); return 0;
    }

    vk_vkGetDeviceQueue(g_dev,g_qfamily,0,&g_queue);

    VkCommandPoolCreateInfo cpci={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex=g_qfamily};
    if(vk_vkCreateCommandPool(g_dev,&cpci,NULL,&g_cmd_pool)!=VK_SUCCESS){
        MT_LOG("[VK] createCommandPool failed\n"); return 0;
    }

    VkDescriptorPoolSize sz={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=4096};
    VkDescriptorPoolCreateInfo dpci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets=1024,.poolSizeCount=1,.pPoolSizes=&sz};
    if(vk_vkCreateDescriptorPool(g_dev,&dpci,NULL,&g_desc_pool)!=VK_SUCCESS){
        MT_LOG("[VK] createDescriptorPool failed\n"); return 0;
    }

    if(!make_layouts()){
        MT_LOG("[VK] make_layouts failed\n"); return 0;
    }
    if(!make_pipelines()){
        MT_LOG("[VK] make_pipelines failed (likely attention shader)\n"); return 0;
    }
    VkPhysicalDeviceProperties _p;
    vk_vkGetPhysicalDeviceProperties(g_phys,&_p);
    g_ts_period = _p.limits.timestampPeriod;
    if(_p.limits.timestampComputeAndGraphics){
        VkQueryPoolCreateInfo qci={.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=2};
        if(vk_vkCreateQueryPool(g_dev,&qci,NULL,&g_qpool)!=VK_SUCCESS) g_qpool=VK_NULL_HANDLE;
    }
    MT_LOG("[VK] init ok, wg_size=%d (limit %u) ts_period=%.1f qpool=%s\n",
           MT_WG_SIZE,g_max_wg,g_ts_period,g_qpool?"on":"off");
    return 1;
}

void mt_vk11_shutdown(void){
    if(g_dev)vk_vkDeviceWaitIdle(g_dev);
    for(uint32_t i=0;i<g_nbufs;i++)buf_destroy(&g_bufs[i]);
    g_nbufs=0;
    if(g_dev){
        if(g_pipe_q4k)vk_vkDestroyPipeline(g_dev,g_pipe_q4k,NULL);
        if(g_pipe_q3k)vk_vkDestroyPipeline(g_dev,g_pipe_q3k,NULL);
        if(g_pipe_q5k)vk_vkDestroyPipeline(g_dev,g_pipe_q5k,NULL);
        if(g_pipe_q6k)vk_vkDestroyPipeline(g_dev,g_pipe_q6k,NULL);
        if(g_pl_q4k)vk_vkDestroyPipelineLayout(g_dev,g_pl_q4k,NULL);
        if(g_qpool)vk_vkDestroyQueryPool(g_dev,g_qpool,NULL);
        if(g_pipe_mv)vk_vkDestroyPipeline(g_dev,g_pipe_mv,NULL);
        if(g_pipe_attn)vk_vkDestroyPipeline(g_dev,g_pipe_attn,NULL);
        if(g_pl_mv)vk_vkDestroyPipelineLayout(g_dev,g_pl_mv,NULL);
        if(g_pl_attn)vk_vkDestroyPipelineLayout(g_dev,g_pl_attn,NULL);
        if(g_dsl_mv)vk_vkDestroyDescriptorSetLayout(g_dev,g_dsl_mv,NULL);
        if(g_dsl_attn)vk_vkDestroyDescriptorSetLayout(g_dev,g_dsl_attn,NULL);
        if(g_desc_pool)vk_vkDestroyDescriptorPool(g_dev,g_desc_pool,NULL);
        if(g_cmd_pool)vk_vkDestroyCommandPool(g_dev,g_cmd_pool,NULL);
        vk_vkDestroyDevice(g_dev,NULL);
    }
    if(g_inst)vk_vkDestroyInstance(g_inst,NULL);
    memset(&g_inst,0,sizeof(g_inst));
}

 
int mt_vk11_alloc_bytes(size_t bytes,int device_local,uint32_t *out_idx){
    if(bytes==0 || !out_idx) return -1;
    mt_buffer b={0};
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT|
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if(device_local){
        VkMemoryPropertyFlags p = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if(buf_create(bytes,usage,p,&b)==0) return buf_register(&b,out_idx);
         

        memset(&b,0,sizeof(b));
    }
    VkMemoryPropertyFlags p2 = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    { int rc = buf_create(bytes,usage,p2,&b); if(rc!=0) return rc; }
    return buf_register(&b,out_idx);
}

int mt_vk11_upload_f32(const float *data,size_t count,uint32_t *out_idx){
    if(!data || count==0 || !out_idx) return -1;
    if(count > SIZE_MAX / sizeof(float)) return -1;
    size_t bytes=count*sizeof(float);
    if(bytes > (size_t)256u*1024u*1024u) return -1;    
    uint32_t dev_i,stg_i;
    if(mt_vk11_alloc_bytes(bytes,1,&dev_i)!=0)return -1;
    if(mt_vk11_alloc_bytes(bytes,0,&stg_i)!=0)return -1;
    if(stg_i >= g_nbufs) return -1;                  
    mt_buffer *stg=&g_bufs[stg_i];
    if(!stg->mem) return -1;                         
    if(!stg->mapped){
        if(vk_vkMapMemory(g_dev,stg->mem,0,bytes,0,&stg->mapped)!=VK_SUCCESS)return -1;
    }
    if(!stg->mapped) return -1;
    memcpy(stg->mapped,data,bytes);

    VkCommandBuffer cb;
    if(submit_wait(&cb)!=0)return -1;
    VkBufferCopy cpy={.size=bytes};
    vk_vkCmdCopyBuffer(cb,g_bufs[stg_i].buf,g_bufs[dev_i].buf,1,&cpy);
    end_submit(cb);
    *out_idx=dev_i;
    return 0;
}

int mt_vk11_readback_f32(uint32_t idx,float *dst,size_t count){
    if(!dst || idx>=g_nbufs || count==0) return -1;
    if(count > SIZE_MAX / sizeof(float)) return -1;
    size_t bytes=count*sizeof(float);
    if(bytes > g_bufs[idx].size) return -1;
    uint32_t stg_i;
    if(mt_vk11_alloc_bytes(bytes,0,&stg_i)!=0)return -1;
    VkCommandBuffer cb;
    if(submit_wait(&cb)!=0)return -1;
    VkBufferCopy cpy={.size=bytes};
    vk_vkCmdCopyBuffer(cb,g_bufs[idx].buf,g_bufs[stg_i].buf,1,&cpy);
    end_submit(cb);
    mt_buffer *stg=&g_bufs[stg_i];
    if(stg->size < bytes) return -1;
    if(!stg->mapped){
        if(vk_vkMapMemory(g_dev,stg->mem,0,bytes,0,&stg->mapped)!=VK_SUCCESS)return -1;
    }
    memcpy(dst,stg->mapped,bytes);
    return 0;
}

int mt_vk11_write_bytes(uint32_t idx,size_t offset,const void *src,size_t len){
    if(idx>=g_nbufs || (src == NULL && len != 0)) return -1;
    mt_buffer *b=&g_bufs[idx];
    if(offset > b->size || len > b->size - offset) return -1;
    if(b->device_local){
        uint32_t stg_i;
        if(mt_vk11_alloc_bytes(len,0,&stg_i)!=0)return -1;
        mt_buffer *stg=&g_bufs[stg_i];
        if(stg->size < len) return -1;
        if(!stg->mapped){
            if(vk_vkMapMemory(g_dev,stg->mem,0,len,0,&stg->mapped)!=VK_SUCCESS)return -1;
        }
        memcpy(stg->mapped,src,len);
        VkCommandBuffer cb;
        if(submit_wait(&cb)!=0)return -1;
        VkBufferCopy cpy={.srcOffset=0,.dstOffset=offset,.size=len};
        vk_vkCmdCopyBuffer(cb,stg->buf,b->buf,1,&cpy);
        end_submit(cb);
        return 0;
    }
    if(!b->mapped){
        if(vk_vkMapMemory(g_dev,b->mem,0,b->size,0,&b->mapped)!=VK_SUCCESS)return -1;
    }
    memcpy((uint8_t*)b->mapped+offset,src,len);
    return 0;
}

 
int mt_vk11_matvec(uint32_t W,uint32_t x,uint32_t y,uint32_t rows,uint32_t cols){
    if(W>=g_nbufs||x>=g_nbufs||y>=g_nbufs)return -1;

    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=g_desc_pool,.descriptorSetCount=1,.pSetLayouts=&g_dsl_mv};
    VkDescriptorSet ds;
    if(vk_vkAllocateDescriptorSets(g_dev,&ai,&ds)!=VK_SUCCESS)return -1;

    VkDescriptorBufferInfo bi[3]={
        {g_bufs[W].buf,0,VK_WHOLE_SIZE},
        {g_bufs[x].buf,0,VK_WHOLE_SIZE},
        {g_bufs[y].buf,0,VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet wr[3];
    for(int i=0;i<3;i++){
        wr[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet=ds,.dstBinding=i,.descriptorCount=1,
            .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo=&bi[i]};
    }
    vk_vkUpdateDescriptorSets(g_dev,3,wr,0,NULL);

    VkCommandBuffer cb;
    if(submit_wait(&cb)!=0)return -1;
    vk_vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,g_pipe_mv);
    vk_vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,g_pl_mv,
                               0,1,&ds,0,NULL);
    struct { uint32_t rows, cols; } pc={rows,cols};
    vk_vkCmdPushConstants(cb,g_pl_mv,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
    uint32_t gx=(rows+MT_WG_SIZE-1)/MT_WG_SIZE;
    vk_vkCmdDispatch(cb,gx,1,1);
    return end_submit(cb);
}

 
int mt_vk11_kv_alloc(uint32_t n_kv,uint32_t head_dim,uint32_t *K,uint32_t *V){
    if(head_dim%32!=0)return -1;
    size_t blocks_per_row=head_dim/32;
    size_t bytes=(size_t)n_kv*blocks_per_row*sizeof(mt_gpu_q4_block);
    if(mt_vk11_alloc_bytes(bytes,1,K)!=0)return -1;
    if(mt_vk11_alloc_bytes(bytes,1,V)!=0)return -1;
    return 0;
}

int mt_vk11_kv_append(uint32_t K,uint32_t V,uint32_t block_off,
                      const float *k_row,const float *v_row,uint32_t head_dim){
    if(head_dim%32!=0)return -1;
    uint32_t nb=head_dim/32;
    block_q4_0 *qk=malloc(nb*sizeof(*qk));
    block_q4_0 *qv=malloc(nb*sizeof(*qv));
    mt_gpu_q4_block *gk=malloc(nb*sizeof(*gk));
    mt_gpu_q4_block *gv=malloc(nb*sizeof(*gv));
    if(!qk||!qv||!gk||!gv){free(qk);free(qv);free(gk);free(gv);return -1;}

    quantize_row_q4_0(k_row,qk,head_dim);
    quantize_row_q4_0(v_row,qv,head_dim);
    pack_q4_0_to_gpu(qk,gk,nb);
    pack_q4_0_to_gpu(qv,gv,nb);

    size_t off=(size_t)block_off*nb*sizeof(mt_gpu_q4_block);
    int r1=mt_vk11_write_bytes(K,off,gk,nb*sizeof(*gk));
    int r2=mt_vk11_write_bytes(V,off,gv,nb*sizeof(*gv));

    free(qk);free(qv);free(gk);free(gv);
    return (r1==0&&r2==0)?0:-1;
}

 
int mt_vk11_attention(uint32_t Q,uint32_t K,uint32_t V,uint32_t out,
                      uint32_t n_heads,uint32_t head_dim,uint32_t n_kv){
    if(Q>=g_nbufs||K>=g_nbufs||V>=g_nbufs||out>=g_nbufs)return -1;

    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=g_desc_pool,.descriptorSetCount=1,.pSetLayouts=&g_dsl_attn};
    VkDescriptorSet ds;
    if(vk_vkAllocateDescriptorSets(g_dev,&ai,&ds)!=VK_SUCCESS)return -1;

    VkDescriptorBufferInfo bi[4]={
        {g_bufs[Q].buf,0,VK_WHOLE_SIZE},
        {g_bufs[K].buf,0,VK_WHOLE_SIZE},
        {g_bufs[V].buf,0,VK_WHOLE_SIZE},
        {g_bufs[out].buf,0,VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet wr[4];
    for(int i=0;i<4;i++){
        wr[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet=ds,.dstBinding=i,.descriptorCount=1,
            .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo=&bi[i]};
    }
    vk_vkUpdateDescriptorSets(g_dev,4,wr,0,NULL);

    VkCommandBuffer cb;
    if(submit_wait(&cb)!=0)return -1;
    vk_vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,g_pipe_attn);
    vk_vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,g_pl_attn,
                               0,1,&ds,0,NULL);
    struct { uint32_t n_kv, head_dim, h; } pc={n_kv,head_dim,0};
    vk_vkCmdPushConstants(cb,g_pl_attn,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
     
    vk_vkCmdDispatch(cb,n_heads,1,1);
    return end_submit(cb);
}

 
int mt_vk11_q4k_init(const uint32_t *spv, size_t spv_len){
    if(!g_dev) return 0;
    VkShaderModule m = make_shader((const unsigned char*)spv, spv_len);
    if(!m){ MT_LOG("[VK] q4k shader create failed\n"); return 0; }

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
    VkPipelineLayoutCreateInfo pli = {.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&g_dsl_mv,
        .pushConstantRangeCount=1,.pPushConstantRanges=&pcr};
    if(vk_vkCreatePipelineLayout(g_dev,&pli,NULL,&g_pl_q4k)!=VK_SUCCESS){
        MT_LOG("[VK] q4k pipeline layout failed\n"); return 0;
    }
    VkComputePipelineCreateInfo ci = {.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m,.pName="main"},
        .layout=g_pl_q4k};
    if(vk_vkCreateComputePipelines(g_dev,VK_NULL_HANDLE,1,&ci,NULL,&g_pipe_q4k)!=VK_SUCCESS){
        MT_LOG("[VK] q4k pipeline create failed\n"); return 0;
    }
    vk_vkDestroyShaderModule(g_dev,m,NULL);
    MT_LOG("[VK] q4k pipeline OK\n");
    return 1;
}

int mt_vk11_q4k_matvec(uint32_t W_buf, size_t W_uint_off,
                       uint32_t x_buf, uint32_t y_buf,
                       uint32_t rows, uint32_t cols,
                       double *out_gpu_ms){
    if(!g_pipe_q4k) return -1;
    if(W_buf>=g_nbufs||x_buf>=g_nbufs||y_buf>=g_nbufs) return -1;
    if(rows == 0 || cols == 0 || cols % 32 != 0 || W_uint_off > 0xFFFFFFFFu) return -1;

    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=g_desc_pool,.descriptorSetCount=1,.pSetLayouts=&g_dsl_mv};
    VkDescriptorSet ds;
    if(vk_vkAllocateDescriptorSets(g_dev,&ai,&ds)!=VK_SUCCESS) return -1;

    VkDescriptorBufferInfo bi[3]={
        {g_bufs[W_buf].buf,0,VK_WHOLE_SIZE},
        {g_bufs[x_buf].buf,0,VK_WHOLE_SIZE},
        {g_bufs[y_buf].buf,0,VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet wr[3];
    for(int i=0;i<3;i++){
        wr[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet=ds,.dstBinding=i,.descriptorCount=1,
            .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&bi[i]};
    }
    vk_vkUpdateDescriptorSets(g_dev,3,wr,0,NULL);

    struct timespec _t0,_t1; clock_gettime(CLOCK_MONOTONIC,&_t0);
    VkCommandBuffer cb;
    if(submit_wait(&cb)!=0) return -1;
    if(g_qpool) vk_vkCmdResetQueryPool(cb,g_qpool,0,2);
    if(g_qpool) vk_vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,g_qpool,0);

    vk_vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,g_pipe_q4k);
    vk_vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,g_pl_q4k,0,1,&ds,0,NULL);
    struct { uint32_t rows, cols, w_off; } pc={rows,cols,(uint32_t)W_uint_off};
    vk_vkCmdPushConstants(cb,g_pl_q4k,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);

    uint32_t wg = 128;   
    uint32_t gx = (rows + wg - 1) / wg;
    vk_vkCmdDispatch(cb,gx,1,1);
    if(g_qpool) vk_vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,g_qpool,1);

    int rc = end_submit(cb);
    clock_gettime(CLOCK_MONOTONIC,&_t1);
    if(rc!=0) return rc;

    if(out_gpu_ms){
        *out_gpu_ms = (_t1.tv_sec-_t0.tv_sec)*1000.0 + (_t1.tv_nsec-_t0.tv_nsec)/1e6;
    }

    if(g_qpool && out_gpu_ms && 0){
        uint64_t ts[2]={0,0};
        if(vk_vkGetQueryPoolResults(g_dev,g_qpool,0,2,sizeof(ts),ts,sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)==VK_SUCCESS){
            *out_gpu_ms = (double)(ts[1]-ts[0]) * (double)g_ts_period / 1e6;
        }
    }
    return 0;
}

int mt_vk11_read_host(uint32_t idx, size_t byte_off, void *dst, size_t len){
    if(idx>=g_nbufs || (dst == NULL && len != 0)) return -1;
    mt_buffer *b=&g_bufs[idx];
    if(byte_off > b->size || len > b->size - byte_off) return -1;
    if(!b->mapped){
        if(vk_vkMapMemory(g_dev,b->mem,0,b->size,0,&b->mapped)!=VK_SUCCESS) return -1;
    }
    memcpy(dst,(uint8_t*)b->mapped+byte_off,len);
    return 0;
}

int mt_vk11_q3k_init(const uint32_t *spv, size_t len){
    if(!g_dev) return 0;
    VkShaderModule m = make_shader((const unsigned char*)spv, len);
    if(!m) return 0;
    VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&g_dsl_mv,.pushConstantRangeCount=1,.pPushConstantRanges=&pcr};
    if(vk_vkCreatePipelineLayout(g_dev,&pli,NULL,&g_pl_q3k)!=VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m,.pName="main"},.layout=g_pl_q3k};
    if(vk_vkCreateComputePipelines(g_dev,VK_NULL_HANDLE,1,&ci,NULL,&g_pipe_q3k)!=VK_SUCCESS) return 0;
    vk_vkDestroyShaderModule(g_dev,m,NULL);
    MT_LOG("[VK] q3k pipeline OK\n");
    return 1;
}
int mt_vk11_q5k_init(const uint32_t *spv, size_t len){
    if(!g_dev) return 0;
    VkShaderModule m = make_shader((const unsigned char*)spv, len);
    if(!m) return 0;
    VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&g_dsl_mv,.pushConstantRangeCount=1,.pPushConstantRanges=&pcr};
    if(vk_vkCreatePipelineLayout(g_dev,&pli,NULL,&g_pl_q5k)!=VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m,.pName="main"},.layout=g_pl_q5k};
    if(vk_vkCreateComputePipelines(g_dev,VK_NULL_HANDLE,1,&ci,NULL,&g_pipe_q5k)!=VK_SUCCESS) return 0;
    vk_vkDestroyShaderModule(g_dev,m,NULL);
    MT_LOG("[VK] q5k pipeline OK\n");
    return 1;
}
int mt_vk11_q6k_init(const uint32_t *spv, size_t len){
    if(!g_dev) return 0;
    VkShaderModule m = make_shader((const unsigned char*)spv, len);
    if(!m) return 0;
    VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo pli={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=1,.pSetLayouts=&g_dsl_mv,.pushConstantRangeCount=1,.pPushConstantRanges=&pcr};
    if(vk_vkCreatePipelineLayout(g_dev,&pli,NULL,&g_pl_q6k)!=VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=m,.pName="main"},.layout=g_pl_q6k};
    if(vk_vkCreateComputePipelines(g_dev,VK_NULL_HANDLE,1,&ci,NULL,&g_pipe_q6k)!=VK_SUCCESS) return 0;
    vk_vkDestroyShaderModule(g_dev,m,NULL);
    MT_LOG("[VK] q6k pipeline OK\n");
    return 1;
}

 
static VkCommandBuffer g_layer_cb = VK_NULL_HANDLE;
static int g_layer_active = 0;
void mt_vk11_begin_layer(void){
    if(g_layer_active) return;
    VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool=g_cmd_pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    if(vk_vkAllocateCommandBuffers(g_dev,&ai,&g_layer_cb)!=VK_SUCCESS) return;
    VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk_vkBeginCommandBuffer(g_layer_cb,&bi);
    g_layer_active = 1;
}
int mt_vk11_end_layer(void){
    if(!g_layer_active) return -1;
    vk_vkEndCommandBuffer(g_layer_cb);
    VkFenceCreateInfo fci={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f; vk_vkCreateFence(g_dev,&fci,NULL,&f);
    VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount=1,.pCommandBuffers=&g_layer_cb};
    vk_vkQueueSubmit(g_queue,1,&si,f);
    vk_vkWaitForFences(g_dev,1,&f,VK_TRUE,UINT64_MAX);
    vk_vkDestroyFence(g_dev,f,NULL);
    vk_vkFreeCommandBuffers(g_dev,g_cmd_pool,1,&g_layer_cb);
    g_layer_cb = VK_NULL_HANDLE;
    g_layer_active = 0;
    return 0;
}
int mt_vk11_quant_matvec(int which, uint32_t W, size_t W_off, uint32_t x, uint32_t y,
                         uint32_t rows, uint32_t cols, double *ms){
    VkPipeline pipe = NULL;
    VkPipelineLayout pl = NULL;
    if(which == 3){ pipe = g_pipe_q3k; pl = g_pl_q3k; }
    else if(which == 4){ pipe = g_pipe_q4k; pl = g_pl_q4k; }
    else if(which == 5){ pipe = g_pipe_q5k; pl = g_pl_q5k; }
    else if(which == 6){ pipe = g_pipe_q6k; pl = g_pl_q6k; }
    if(!pipe || !pl) return -1;

    VkDescriptorSetAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool=g_desc_pool,.descriptorSetCount=1,.pSetLayouts=&g_dsl_mv};
    VkDescriptorSet ds;
    if(vk_vkAllocateDescriptorSets(g_dev,&ai,&ds)!=VK_SUCCESS) return -1;
    VkDescriptorBufferInfo bi[3]={
        {g_bufs[W].buf,0,VK_WHOLE_SIZE},{g_bufs[x].buf,0,VK_WHOLE_SIZE},{g_bufs[y].buf,0,VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[3];
    for(int i=0;i<3;i++) wr[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet=ds,.dstBinding=i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&bi[i]};
    vk_vkUpdateDescriptorSets(g_dev,3,wr,0,NULL);

    VkCommandBuffer cb;
    int own_cb = 0;
    if(g_layer_active){
        cb = g_layer_cb;
    } else {
        if(submit_wait(&cb)!=0) return -1;
        own_cb = 1;
    }
    vk_vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
    vk_vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,NULL);
    struct { uint32_t rows, cols, w_off; } pc={rows,cols,(uint32_t)W_off};
    vk_vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
    uint32_t gx = (rows+127)/128;
    vk_vkCmdDispatch(cb,gx,1,1);
    if(own_cb) return end_submit(cb);
    return 0;
}
