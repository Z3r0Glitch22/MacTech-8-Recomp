// MT8 Full Native Integration Mandate (V14A167) — native Metal 4 renderer GPU selftest.
// Exercises the independent MT8NativeRenderer C ABI directly on hardware:
// resources, AOT/dynamic shader compile, compute pipeline + descriptor set + push constants,
// graphics render pass + draw, render target clear, buffer/image transfers, fences,
// genuine Metal 4 timestamps, MetalFX spatial scaling and completion-safe retirement.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "MT8NativeRenderer.h"
#include "MT8NativeEngineBridge.h"
#include "MT8NativeHubBatch.h"
#include "MT8NativeRT.h"

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (cond) { printf("[MT8-NATIVE-RENDERER] PASS " fmt "\n", ##__VA_ARGS__); } \
    else { printf("[MT8-NATIVE-RENDERER] FAIL " fmt "\n", ##__VA_ARGS__); g_failures++; } \
} while (0)

static const char *kMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void fill_vals(device uint *out [[buffer(0)]], constant uint &base [[buffer(1)]],\n"
"                      uint gid [[thread_position_in_grid]]) {\n"
"    out[gid] = base + gid * 3u;\n"
"}\n"
"kernel void add_vals(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],\n"
"                     constant uint &delta [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
"    out[gid] = in[gid] + delta;\n"
"}\n"
"struct VOut { float4 pos [[position]]; };\n"
"vertex VOut vs_tri(uint vid [[vertex_id]]) {\n"
"    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
"    VOut o; o.pos = float4(p[vid], 0.0, 1.0); return o;\n"
"}\n"
"fragment float4 fs_plain() { return float4(0.2, 0.4, 0.6, 1.0); }\n"
"kernel void sample_tex(texture2d<float, access::sample> tex [[texture(0)]],\n"
"                       sampler smp [[sampler(0)]], device float4 *out [[buffer(0)]],\n"
"                       uint2 gid [[thread_position_in_grid]]) {\n"
"    out[gid.y * 8u + gid.x] = tex.sample(smp, float2((float(gid.x) + 0.5) / 8.0, (float(gid.y) + 0.5) / 8.0));\n"
"}\n"
"struct ArgSet0 { device uint *out [[id(0)]]; };\n"
"kernel void argbuf_fill(constant ArgSet0 &set0 [[buffer(0)]], constant uint &base [[buffer(1)]],\n"
"                        uint gid [[thread_position_in_grid]]) { set0.out[gid] = base + gid * 2u; }\n";

static void *nr_hub_append(uint8_t *buf, uint32_t *used, uint16_t code, uint32_t bytes) {
    MT8HubOpHeader *h = (MT8HubOpHeader *)(buf + *used);
    memset(h, 0, sizeof *h);
    h->code = code; h->payload_bytes = bytes; h->seq = *used;
    void *p = (void *)(h + 1);
    memset(p, 0, bytes);
    *used += (uint32_t)sizeof(*h) + bytes;
    return p;
}

static int run_compute_and_render(MT8NRContext ctx) {
    char err[256] = {0};
    MT8NRShaderLibrary lib = NULL;
    int rc = mt8nr_shader_library_from_msl(ctx, kMSL, "selftest-msl", &lib, err, sizeof err);
    CHECK(rc == MT8NR_OK && lib != NULL, "msl-compile rc=%d err=%s", rc, err);
    if (!lib) return -1;

    MT8NRShaderModule m_fill = NULL, m_add = NULL, m_vs = NULL, m_fs = NULL;
    mt8nr_shader_module_create_from_library(lib, "fill_vals", "fill_vals", &m_fill, err, sizeof err);
    mt8nr_shader_module_create_from_library(lib, "add_vals", "add_vals", &m_add, err, sizeof err);
    mt8nr_shader_module_create_from_library(lib, "vs_tri", "vs_tri", &m_vs, err, sizeof err);
    mt8nr_shader_module_create_from_library(lib, "fs_plain", "fs_plain", &m_fs, err, sizeof err);
    CHECK(m_fill && m_add && m_vs && m_fs, "shader-modules fill=%p add=%p vs=%p fs=%p", m_fill, m_add, m_vs, m_fs);

    // Buffers (shared so CPU can verify).
    MT8NRBuffer bufA = NULL, bufB = NULL, readback = NULL;
    mt8nr_buffer_create_bound(ctx, 256 * 4, MT8NR_BUF_STORAGE, MT8NR_STORAGE_SHARED, NULL, "A", &bufA, err, sizeof err);
    mt8nr_buffer_create_bound(ctx, 256 * 4, MT8NR_BUF_STORAGE, MT8NR_STORAGE_SHARED, NULL, "B", &bufB, err, sizeof err);
    mt8nr_buffer_create_bound(ctx, 16 * 16 * 4, MT8NR_BUF_TRANSFER_DST, MT8NR_STORAGE_SHARED, NULL, "readback", &readback, err, sizeof err);
    CHECK(bufA && bufB && readback, "buffers-create a=%p b=%p rb=%p", bufA, bufB, readback);
    printf("[MT8-NATIVE-RENDERER] INFO buffer-size a=%llu b=%llu addr_nonzero=%d\n",
           (unsigned long long)mt8nr_buffer_size(bufA), (unsigned long long)mt8nr_buffer_size(bufB),
           mt8nr_buffer_device_address(bufA) != 0);

    // Descriptor layouts: fill -> [0]; add -> [0,1]; empty layout for graphics.
    MT8NRDescriptorLayout dl_fill = NULL, dl_add = NULL, dl_empty = NULL;
    MT8NRDescriptorBinding bf[1] = { { 0, MT8NR_DESC_STORAGE_BUFFER, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 } };
    MT8NRDescriptorBinding ba[2] = {
        { 0, MT8NR_DESC_STORAGE_BUFFER, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 },
        { 1, MT8NR_DESC_STORAGE_BUFFER, 1, MT8NR_STAGE_COMPUTE, 1, 0, 0, 0 },
    };
    MT8NRDescriptorBinding be[1] = { { 0, MT8NR_DESC_STORAGE_BUFFER, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 } };
    rc = mt8nr_descriptor_layout_create(ctx, bf, 1, "dl_fill", &dl_fill, err, sizeof err);
    int rc2 = mt8nr_descriptor_layout_create(ctx, ba, 2, "dl_add", &dl_add, err, sizeof err);
    int rc3 = mt8nr_descriptor_layout_create(ctx, be, 1, "dl_empty", &dl_empty, err, sizeof err);
    CHECK(rc == MT8NR_OK && rc2 == MT8NR_OK && rc3 == MT8NR_OK, "descriptor-layouts %d/%d/%d", rc, rc2, rc3);

    MT8NRPushConstantRange pr_fill = { MT8NR_STAGE_COMPUTE, 0, 4, 1 };
    MT8NRPushConstantRange pr_add = { MT8NR_STAGE_COMPUTE, 0, 4, 2 };
    MT8NRPipelineLayout pl_fill = NULL, pl_add = NULL, pl_gfx = NULL;
    mt8nr_pipeline_layout_create(ctx, &dl_fill, 1, &pr_fill, 1, "pl_fill", &pl_fill, err, sizeof err);
    mt8nr_pipeline_layout_create(ctx, &dl_add, 1, &pr_add, 1, "pl_add", &pl_add, err, sizeof err);
    mt8nr_pipeline_layout_create(ctx, NULL, 0, NULL, 0, "pl_gfx", &pl_gfx, err, sizeof err);
    CHECK(pl_fill && pl_add && pl_gfx, "pipeline-layouts %p %p %p", pl_fill, pl_add, pl_gfx);

    MT8NRDescriptorPool dpool = NULL;
    mt8nr_descriptor_pool_create(ctx, 8, 64, "selftest-pool", &dpool, err, sizeof err);
    MT8NRDescriptorSet set_fill = NULL, set_add = NULL;
    mt8nr_descriptor_set_allocate(dpool, dl_fill, &set_fill, err, sizeof err);
    mt8nr_descriptor_set_allocate(dpool, dl_add, &set_add, err, sizeof err);
    MT8NRDescriptorWrite wf = {0};
    wf.binding = 0; wf.type = MT8NR_DESC_STORAGE_BUFFER; wf.buffer = bufA;
    MT8NRDescriptorWrite wa0 = {0}, wa1 = {0};
    wa0.binding = 0; wa0.type = MT8NR_DESC_STORAGE_BUFFER; wa0.buffer = bufA;
    wa1.binding = 1; wa1.type = MT8NR_DESC_STORAGE_BUFFER; wa1.buffer = bufB;
    rc = mt8nr_descriptor_set_write(set_fill, &wf);
    rc2 = mt8nr_descriptor_set_write(set_add, &wa0);
    rc3 = mt8nr_descriptor_set_write(set_add, &wa1);
    CHECK(set_fill && set_add && rc == MT8NR_OK && rc2 == MT8NR_OK && rc3 == MT8NR_OK,
          "descriptor-writes %d/%d/%d", rc, rc2, rc3);

    MT8NRPipeline p_fill = NULL, p_add = NULL, p_gfx = NULL;
    rc = mt8nr_compute_pipeline_create(ctx, pl_fill, m_fill, "fill_vals", "fill_pipe", &p_fill, err, sizeof err);
    rc2 = mt8nr_compute_pipeline_create(ctx, pl_add, m_add, "add_vals", "add_pipe", &p_add, err, sizeof err);
    CHECK(rc == MT8NR_OK && rc2 == MT8NR_OK && p_fill && p_add, "compute-pipelines %d/%d err=%s", rc, rc2, err);

    MT8NRGraphicsPipelineDesc gd = {0};
    gd.color_formats[0] = MT8NR_FMT_R8G8B8A8_UNORM;
    gd.color_count = 1;
    gd.write_r = gd.write_g = gd.write_b = gd.write_a = 1;
    gd.depth_test = 0; gd.depth_write = 0; gd.cull_mode = 0; gd.triangle_fill = 0; gd.topology = 0;
    gd.label = "gfx_pipe";
    rc = mt8nr_graphics_pipeline_create(ctx, pl_gfx, m_vs, "vs_tri", m_fs, "fs_plain", &gd, &p_gfx, err, sizeof err);
    CHECK(rc == MT8NR_OK && p_gfx != NULL && mt8nr_pipeline_kind(p_fill) == 1 && mt8nr_pipeline_kind(p_gfx) == 2,
          "graphics-pipeline rc=%d err=%s", rc, err);

    // Render target image RGBA8 16x16 + readback.
    MT8NRImage color = NULL;
    MT8NRImageDesc idesc; memset(&idesc, 0, sizeof idesc);
    idesc.width = 16; idesc.height = 16; idesc.depth = 1; idesc.mip_levels = 1; idesc.array_layers = 1;
    idesc.format = MT8NR_FMT_R8G8B8A8_UNORM;
    idesc.usage = MT8NR_IMG_COLOR_ATTACHMENT | MT8NR_IMG_TRANSFER_SRC | MT8NR_IMG_SAMPLED;
    idesc.storage = MT8NR_STORAGE_SHARED;
    idesc.label = "selftest-color";
    rc = mt8nr_image_create_bound(ctx, &idesc, &color, err, sizeof err);
    MT8NRImageViewDesc vdesc = { color, MT8NR_FMT_R8G8B8A8_UNORM, 0, 1, 0, 1, "color-view" };
    MT8NRImageView view = NULL;
    rc2 = mt8nr_image_view_create(&vdesc, &view, err, sizeof err);
    CHECK(rc == MT8NR_OK && rc2 == MT8NR_OK && color && view, "render-image rc=%d/%d err=%s", rc, rc2, err);

    MT8NRRenderTargetDesc rtd = {0};
    rtd.colors[0].view = view;
    rtd.colors[0].load_op = 1; // clear
    rtd.colors[0].store_op = 0; // store
    rtd.colors[0].clear_color[0] = 0.25f; rtd.colors[0].clear_color[1] = 0.5f;
    rtd.colors[0].clear_color[2] = 0.75f; rtd.colors[0].clear_color[3] = 1.0f;
    rtd.color_count = 1; rtd.width = 16; rtd.height = 16; rtd.layers = 1; rtd.label = "clear-rt";
    MT8NRRenderTarget rt_clear = NULL, rt_draw = NULL;
    rc = mt8nr_render_target_create(ctx, &rtd, &rt_clear, err, sizeof err);
    rtd.colors[0].clear_color[0] = 0.0f; rtd.colors[0].clear_color[1] = 0.0f;
    rtd.colors[0].clear_color[2] = 0.0f; rtd.colors[0].clear_color[3] = 1.0f;
    rc2 = mt8nr_render_target_create(ctx, &rtd, &rt_draw, err, sizeof err);
    CHECK(rc == MT8NR_OK && rc2 == MT8NR_OK && rt_clear && rt_draw, "render-targets %d/%d", rc, rc2);

    // Command objects: fence, timestamps, command pool + command.
    MT8NRFence fence = NULL;
    mt8nr_fence_create(ctx, &fence, err, sizeof err);
    MT8NRTimestampPool tsp = NULL;
    mt8nr_timestamp_pool_create(ctx, 4, "selftest-ts", &tsp, err, sizeof err);
    MT8NRCommandPool cmdpool = NULL;
    mt8nr_command_pool_create(ctx, "selftest-cmdpool", &cmdpool, err, sizeof err);
    MT8NRCommand cmd = NULL;
    mt8nr_command_allocate(cmdpool, &cmd, err, sizeof err);
    CHECK(fence && tsp && cmdpool && cmd && mt8nr_timestamp_pool_count(tsp) == 4, "sync-command-objects ok");

    // Command 1: fill -> add compute chain + timestamps.
    rc = mt8nr_command_begin(cmd, err, sizeof err);
    rc = rc ?: mt8nr_cmd_bind_pipeline(cmd, p_fill);
    rc = rc ?: mt8nr_cmd_bind_descriptor_set(cmd, 0, set_fill, 0, NULL);
    uint32_t base = 100;
    rc = rc ?: mt8nr_cmd_push_constants(cmd, MT8NR_STAGE_COMPUTE, 0, sizeof base, &base);
    rc = rc ?: mt8nr_cmd_dispatch(cmd, 256, 1, 1);
    rc = rc ?: mt8nr_cmd_write_timestamp(cmd, tsp, 0);
    rc = rc ?: mt8nr_cmd_bind_pipeline(cmd, p_add);
    rc = rc ?: mt8nr_cmd_bind_descriptor_set(cmd, 0, set_add, 0, NULL);
    uint32_t delta = 7;
    rc = rc ?: mt8nr_cmd_push_constants(cmd, MT8NR_STAGE_COMPUTE, 0, sizeof delta, &delta);
    rc = rc ?: mt8nr_cmd_dispatch(cmd, 256, 1, 1);
    rc = rc ?: mt8nr_cmd_write_timestamp(cmd, tsp, 1);
    rc = rc ?: mt8nr_command_end(cmd, err, sizeof err);
    CHECK(rc == MT8NR_OK, "compute-record rc=%d err=%s", rc, err);
    uint64_t fenceVal = 0;
    rc = mt8nr_queue_submit(ctx, cmd, fence, &fenceVal, err, sizeof err);
    int wrc = mt8nr_fence_wait(fence, 5000);
    int frc = mt8nr_command_wait_feedback(cmd, 5000);
    uint32_t signaled = 0; mt8nr_fence_status(fence, &signaled);
    CHECK(rc == MT8NR_OK && wrc == MT8NR_OK && frc == MT8NR_OK && fenceVal > 0 && signaled == 1,
          "compute-submit fence_value=%llu wait=%d feedback=%d signaled=%u",
          (unsigned long long)fenceVal, wrc, frc, signaled);

    const uint32_t *pa = (const uint32_t *)mt8nr_buffer_map(bufA, 0, 256 * 4);
    const uint32_t *pb = (const uint32_t *)mt8nr_buffer_map(bufB, 0, 256 * 4);
    int okA = pa != NULL, okB = pb != NULL;
    for (uint32_t i = 0; i < 256; i++) {
        if (!pa || pa[i] != 100u + i * 3u) okA = 0;
        if (!pb || pb[i] != 107u + i * 3u) okB = 0;
    }
    CHECK(okA && okB, "compute-results fill[0]=%u fill[255]=%u add[0]=%u add[255]=%u",
          pa ? pa[0] : 0u, pa ? pa[255] : 0u, pb ? pb[0] : 0u, pb ? pb[255] : 0u);
    mt8nr_buffer_unmap(bufA); mt8nr_buffer_unmap(bufB);

    MT8NRTimestampResult tsr[2] = {{0}};
    int trc = mt8nr_timestamp_pool_get_results(tsp, 0, 2, tsr, 5000);
    CHECK(trc == MT8NR_OK && tsr[0].available && tsr[1].available && tsr[0].value > 0 && tsr[1].value >= tsr[0].value,
          "gpu-timestamps rc=%d t0=%llu t1=%llu delta_ticks=%lld", trc,
          (unsigned long long)tsr[0].value, (unsigned long long)tsr[1].value,
          (long long)(tsr[1].value - tsr[0].value));
    double gs = 0, ge = 0;
    int grc = mt8nr_command_gpu_times(cmd, &gs, &ge);
    CHECK(grc == MT8NR_OK && gs > 0 && ge >= gs, "feedback-gpu-times rc=%d start=%.3f end=%.3f delta_us=%.1f",
          grc, gs, ge, (ge - gs) * 1e6);

    // Command 2: clear-only render pass + readback.
    rc = mt8nr_command_begin(cmd, err, sizeof err);
    rc = rc ?: mt8nr_cmd_begin_render_pass(cmd, rt_clear, err, sizeof err);
    rc = rc ?: mt8nr_cmd_end_render_pass(cmd);
    rc = rc ?: mt8nr_cmd_copy_image_to_buffer(cmd, color, 0, 0, readback, 0, 16, 16, 16 * 4);
    rc = rc ?: mt8nr_command_end(cmd, err, sizeof err);
    rc = rc ?: mt8nr_queue_submit(ctx, cmd, fence, &fenceVal, err, sizeof err);
    wrc = mt8nr_fence_wait(fence, 5000);
    frc = mt8nr_command_wait_feedback(cmd, 5000);
    const uint8_t *px = (const uint8_t *)mt8nr_buffer_map(readback, 0, 16 * 16 * 4);
    int okClear = px && abs((int)px[0] - 64) <= 1 && abs((int)px[1] - 128) <= 1 &&
                  abs((int)px[2] - 191) <= 1 && abs((int)px[3] - 255) <= 1;
    CHECK(rc == MT8NR_OK && wrc == MT8NR_OK && frc == MT8NR_OK && okClear,
          "render-clear-readback rc=%d pixel=%u,%u,%u,%u", rc, px ? px[0] : 0u, px ? px[1] : 0u,
          px ? px[2] : 0u, px ? px[3] : 0u);
    mt8nr_buffer_unmap(readback);

    // Command 3: graphics pipeline draw (fullscreen triangle) + readback.
    rc = mt8nr_command_begin(cmd, err, sizeof err);
    rc = rc ?: mt8nr_cmd_begin_render_pass(cmd, rt_draw, err, sizeof err);
    rc = rc ?: mt8nr_cmd_bind_pipeline(cmd, p_gfx);
    rc = rc ?: mt8nr_cmd_draw(cmd, 3, 1, 0, 0);
    rc = rc ?: mt8nr_cmd_end_render_pass(cmd);
    rc = rc ?: mt8nr_cmd_copy_image_to_buffer(cmd, color, 0, 0, readback, 0, 16, 16, 16 * 4);
    rc = rc ?: mt8nr_command_end(cmd, err, sizeof err);
    rc = rc ?: mt8nr_queue_submit(ctx, cmd, fence, &fenceVal, err, sizeof err);
    wrc = mt8nr_fence_wait(fence, 5000);
    frc = mt8nr_command_wait_feedback(cmd, 5000);
    px = (const uint8_t *)mt8nr_buffer_map(readback, 0, 16 * 16 * 4);
    int okDraw = px && abs((int)px[0] - 51) <= 2 && abs((int)px[1] - 102) <= 2 &&
                 abs((int)px[2] - 153) <= 2 && abs((int)px[3] - 255) <= 1;
    CHECK(rc == MT8NR_OK && wrc == MT8NR_OK && frc == MT8NR_OK && okDraw,
          "render-draw-readback rc=%d pixel=%u,%u,%u,%u", rc, px ? px[0] : 0u, px ? px[1] : 0u,
          px ? px[2] : 0u, px ? px[3] : 0u);
    mt8nr_buffer_unmap(readback);

    // Texture upload + sampled-image/sampler argument-table binding test.
    {
        MT8NRShaderModule m_sample = NULL;
        mt8nr_shader_module_create_from_library(lib, "sample_tex", "sample_tex", &m_sample, err, sizeof err);
        MT8NRDescriptorBinding bt[3] = {
            { 0, MT8NR_DESC_SAMPLED_IMAGE, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 },
            { 1, MT8NR_DESC_SAMPLER, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 },
            { 2, MT8NR_DESC_STORAGE_BUFFER, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 },
        };
        MT8NRDescriptorLayout dl_tex = NULL;
        mt8nr_descriptor_layout_create(ctx, bt, 3, "dl_tex", &dl_tex, err, sizeof err);
        MT8NRPipelineLayout pl_tex = NULL;
        mt8nr_pipeline_layout_create(ctx, &dl_tex, 1, NULL, 0, "pl_tex", &pl_tex, err, sizeof err);
        MT8NRPipeline p_tex = NULL;
        mt8nr_compute_pipeline_create(ctx, pl_tex, m_sample, "sample_tex", "tex_pipe", &p_tex, err, sizeof err);
        MT8NRImageDesc tid; memset(&tid, 0, sizeof tid);
        tid.width = 8; tid.height = 8; tid.depth = 1; tid.mip_levels = 1; tid.array_layers = 1;
        tid.format = MT8NR_FMT_R8G8B8A8_UNORM; tid.usage = MT8NR_IMG_SAMPLED | MT8NR_IMG_TRANSFER_DST;
        tid.storage = MT8NR_STORAGE_SHARED; tid.label = "tex-src";
        MT8NRImage tex_img = NULL;
        mt8nr_image_create_bound(ctx, &tid, &tex_img, err, sizeof err);
        MT8NRImageViewDesc tvd = { tex_img, MT8NR_FMT_R8G8B8A8_UNORM, 0, 1, 0, 1, "tex-view" };
        MT8NRImageView tex_view = NULL;
        mt8nr_image_view_create(&tvd, &tex_view, err, sizeof err);
        MT8NRSamplerDesc sd; memset(&sd, 0, sizeof sd);
        sd.min_filter = 1; sd.mag_filter = 1; sd.mip_filter = 0;
        sd.address_u = sd.address_v = sd.address_w = 2; sd.max_anisotropy = 1;
        sd.max_lod = 0.0f; sd.min_lod = 0.0f;
        MT8NRSampler sampler = NULL;
        mt8nr_sampler_create(ctx, &sd, &sampler, err, sizeof err);
        MT8NRBuffer upload = NULL, tex_out = NULL;
        uint8_t pixels[8 * 8 * 4];
        for (int i = 0; i < 64; i++) { pixels[i*4+0]=128; pixels[i*4+1]=64; pixels[i*4+2]=192; pixels[i*4+3]=255; }
        mt8nr_buffer_create_bound(ctx, sizeof pixels, MT8NR_BUF_TRANSFER_SRC, MT8NR_STORAGE_SHARED, pixels, "tex-upload", &upload, err, sizeof err);
        mt8nr_buffer_create_bound(ctx, 64 * 16, MT8NR_BUF_STORAGE, MT8NR_STORAGE_SHARED, NULL, "tex-out", &tex_out, err, sizeof err);
        MT8NRDescriptorSet set_tex = NULL;
        mt8nr_descriptor_set_allocate(dpool, dl_tex, &set_tex, err, sizeof err);
        MT8NRDescriptorWrite tw[3]; memset(tw, 0, sizeof tw);
        tw[0].binding = 0; tw[0].type = MT8NR_DESC_SAMPLED_IMAGE; tw[0].image_view = tex_view;
        tw[1].binding = 1; tw[1].type = MT8NR_DESC_SAMPLER; tw[1].sampler = sampler;
        tw[2].binding = 2; tw[2].type = MT8NR_DESC_STORAGE_BUFFER; tw[2].buffer = tex_out;
        int twrc = set_tex ? (mt8nr_descriptor_set_write(set_tex, &tw[0]) ?: mt8nr_descriptor_set_write(set_tex, &tw[1]) ?: mt8nr_descriptor_set_write(set_tex, &tw[2])) : -1;
        int src = mt8nr_command_begin(cmd, err, sizeof err);
        src = src ?: mt8nr_cmd_copy_buffer_to_image(cmd, upload, 0, tex_img, 0, 0, 8, 8, 32);
        src = src ?: mt8nr_cmd_bind_pipeline(cmd, p_tex);
        src = src ?: mt8nr_cmd_bind_descriptor_set(cmd, 0, set_tex, 0, NULL);
        src = src ?: mt8nr_cmd_dispatch(cmd, 8, 8, 1);
        src = src ?: mt8nr_command_end(cmd, err, sizeof err);
        src = src ?: mt8nr_queue_submit(ctx, cmd, fence, NULL, err, sizeof err);
        int sw = mt8nr_fence_wait(fence, 5000), sf = mt8nr_command_wait_feedback(cmd, 5000);
        const float *out = (const float *)mt8nr_buffer_map(tex_out, 0, 64 * 16);
        int texOk = out != NULL && twrc == MT8NR_OK && p_tex && tex_view && sampler && tex_img;
        if (out) {
            for (int i = 0; i < 64; i++) {
                if (fabsf(out[i*4+0] - 0.50196f) > 0.05f || fabsf(out[i*4+1] - 0.25098f) > 0.05f ||
                    fabsf(out[i*4+2] - 0.75294f) > 0.05f || fabsf(out[i*4+3] - 1.0f) > 0.05f) { texOk = 0; break; }
            }
        }
        CHECK(src == MT8NR_OK && sw == MT8NR_OK && sf == MT8NR_OK && texOk,
              "texture-sample-argtable rc=%d sample=%.4f,%.4f,%.4f,%.4f", src,
              out ? out[0] : 0.0f, out ? out[1] : 0.0f, out ? out[2] : 0.0f, out ? out[3] : 0.0f);
        if (out) mt8nr_buffer_unmap(tex_out);
        if (set_tex) mt8nr_descriptor_set_free(set_tex);
        if (upload) mt8nr_buffer_destroy(upload);
        if (tex_out) mt8nr_buffer_destroy(tex_out);
        if (sampler) mt8nr_sampler_destroy(sampler);
        if (tex_view) mt8nr_image_view_destroy(tex_view);
        if (tex_img) mt8nr_image_destroy(tex_img);
        if (p_tex) mt8nr_pipeline_destroy(p_tex);
        if (pl_tex) mt8nr_pipeline_layout_destroy(pl_tex);
        if (dl_tex) mt8nr_descriptor_layout_destroy(dl_tex);
        if (m_sample) mt8nr_shader_module_destroy(m_sample);
    }

    // Argument-buffer descriptor set (spvDescriptorSetBuffer-style struct) test.
    {
        MT8NRShaderModule m_arg = NULL;
        mt8nr_shader_module_create_from_library(lib, "argbuf_fill", "argbuf_fill", &m_arg, err, sizeof err);
        MT8NRDescriptorBinding ab[1] = { { 0, MT8NR_DESC_STORAGE_BUFFER, 1, MT8NR_STAGE_COMPUTE, 0, 0, 0, 0 } };
        MT8NRDescriptorLayout dl_arg = NULL;
        mt8nr_descriptor_layout_create_argument(ctx, ab, 1, "dl_arg", &dl_arg, err, sizeof err);
        MT8NRPushConstantRange pcr = { MT8NR_STAGE_COMPUTE, 0, 4, 1 };
        MT8NRPipelineLayout pl_arg = NULL;
        mt8nr_pipeline_layout_create(ctx, &dl_arg, 1, &pcr, 1, "pl_arg", &pl_arg, err, sizeof err);
        MT8NRPipeline p_arg = NULL;
        mt8nr_compute_pipeline_create(ctx, pl_arg, m_arg, "argbuf_fill", "arg_pipe", &p_arg, err, sizeof err);
        mt8nr_pipeline_set_threadgroup(p_arg, 32, 1, 1);
        MT8NRBuffer argOut = NULL;
        mt8nr_buffer_create_bound(ctx, 64 * 4, MT8NR_BUF_STORAGE, MT8NR_STORAGE_SHARED, NULL, "arg-out", &argOut, err, sizeof err);
        MT8NRDescriptorSet set_arg = NULL;
        mt8nr_descriptor_set_allocate(dpool, dl_arg, &set_arg, err, sizeof err);
        MT8NRDescriptorWrite awrite; memset(&awrite, 0, sizeof awrite);
        awrite.binding = 0; awrite.type = MT8NR_DESC_STORAGE_BUFFER; awrite.buffer = argOut;
        int awrc = set_arg ? mt8nr_descriptor_set_write(set_arg, &awrite) : -1;
        int c0 = mt8nr_command_begin(cmd, err, sizeof err);
        c0 = c0 ?: mt8nr_cmd_bind_pipeline(cmd, p_arg);
        c0 = c0 ?: mt8nr_cmd_bind_descriptor_set(cmd, 0, set_arg, 0, NULL);
        uint32_t base11 = 11;
        c0 = c0 ?: mt8nr_cmd_push_constants(cmd, MT8NR_STAGE_COMPUTE, 0, 4, &base11);
        c0 = c0 ?: mt8nr_cmd_dispatch_workgroups(cmd, 2, 1, 1);
        c0 = c0 ?: mt8nr_command_end(cmd, err, sizeof err);
        c0 = c0 ?: mt8nr_queue_submit(ctx, cmd, fence, NULL, err, sizeof err);
        int aw = mt8nr_fence_wait(fence, 5000), af = mt8nr_command_wait_feedback(cmd, 5000);
        const uint32_t *ao = (const uint32_t *)mt8nr_buffer_map(argOut, 0, 64 * 4);
        int argOk = (p_arg && dl_arg && pl_arg && m_arg && set_arg && argOut && awrc == MT8NR_OK &&
                     c0 == MT8NR_OK && aw == MT8NR_OK && af == MT8NR_OK && ao);
        for (int i = 0; ao && i < 64; i++) if (ao[i] != 11u + (uint32_t)i * 2u) argOk = 0;
        CHECK(argOk, "argument-buffer-descriptor-set rc=%d out0=%u out63=%u err=%s", c0,
              ao ? ao[0] : 0u, ao ? ao[63] : 0u, err);
        if (ao) mt8nr_buffer_unmap(argOut);
        if (set_arg) mt8nr_descriptor_set_free(set_arg);
        if (argOut) mt8nr_buffer_destroy(argOut);
        if (p_arg) mt8nr_pipeline_destroy(p_arg);
        if (pl_arg) mt8nr_pipeline_layout_destroy(pl_arg);
        if (dl_arg) mt8nr_descriptor_layout_destroy(dl_arg);
        if (m_arg) mt8nr_shader_module_destroy(m_arg);
    }

    // Engine hub batch frontend: serialized MT8HubBatch stream executes via native Metal 4.
    {
        MT8NREngineBridge bridge = NULL;
        char berr[128] = {0};
        int brc = mt8nr_engine_bridge_create(ctx, &bridge, berr, sizeof berr);
        int rr = (bridge ? mt8nr_engine_bridge_register_pipeline(bridge, 0x3001, p_fill) : -1);
        rr = rr ?: (bridge ? mt8nr_engine_bridge_register_pipeline(bridge, 0x3002, p_add) : -1);
        rr = rr ?: (bridge ? mt8nr_engine_bridge_register_descriptor_set(bridge, 0x4001, set_fill) : -1);
        rr = rr ?: (bridge ? mt8nr_engine_bridge_register_descriptor_set(bridge, 0x4002, set_add) : -1);
        rr = rr ?: (bridge ? mt8nr_engine_bridge_register_command(bridge, 0x2001, cmd) : -1);
        rr = rr ?: (bridge ? mt8nr_engine_bridge_register_pipeline(bridge, 0x3003, p_gfx) : -1);
        int tg1 = mt8nr_pipeline_set_threadgroup(p_fill, 32, 1, 1);
        int tg2 = mt8nr_pipeline_set_threadgroup(p_add, 32, 1, 1);
        int c0 = mt8nr_command_begin(cmd, err, sizeof err);
        MT8HubBatch *batch = (MT8HubBatch *)calloc(1, sizeof *batch);
        uint8_t *stream = (uint8_t *)calloc(1, 4096);
        uint32_t used = 0, ops = 0;
        if (batch && stream) {
            MT8HubBindPipeline *bp = (MT8HubBindPipeline *)nr_hub_append(stream, &used, MT8_HUB_OP_BIND_PIPELINE, sizeof *bp);
            bp->bind_point = 1; bp->pipeline = 0x3001; ops++;
            MT8HubBindDescriptorSets *bs = (MT8HubBindDescriptorSets *)nr_hub_append(stream, &used, MT8_HUB_OP_BIND_DESCRIPTOR_SETS, sizeof *bs);
            bs->bind_point = 1; bs->first_set = 0; bs->set_count = 1; bs->sets[0] = 0x4001; ops++;
            uint32_t pbytes = (uint32_t)sizeof(MT8HubPushConstantsHeader) + 8;
            MT8HubPushConstantsHeader *ph = (MT8HubPushConstantsHeader *)nr_hub_append(stream, &used, MT8_HUB_OP_PUSH_CONSTANTS, pbytes);
            ph->stage_flags = 0x20; ph->offset = 0; ph->size = 4; uint32_t v5 = 5; memcpy((uint8_t *)(ph + 1), &v5, 4); ops++;
            MT8HubDispatch *dp = (MT8HubDispatch *)nr_hub_append(stream, &used, MT8_HUB_OP_DISPATCH, sizeof *dp);
            dp->x = 8; dp->y = 1; dp->z = 1; ops++;
            bp = (MT8HubBindPipeline *)nr_hub_append(stream, &used, MT8_HUB_OP_BIND_PIPELINE, sizeof *bp);
            bp->bind_point = 1; bp->pipeline = 0x3002; ops++;
            bs = (MT8HubBindDescriptorSets *)nr_hub_append(stream, &used, MT8_HUB_OP_BIND_DESCRIPTOR_SETS, sizeof *bs);
            bs->bind_point = 1; bs->first_set = 0; bs->set_count = 1; bs->sets[0] = 0x4002; ops++;
            ph = (MT8HubPushConstantsHeader *)nr_hub_append(stream, &used, MT8_HUB_OP_PUSH_CONSTANTS, pbytes);
            ph->stage_flags = 0x20; ph->offset = 0; ph->size = 4; uint32_t v9 = 9; memcpy((uint8_t *)(ph + 1), &v9, 4); ops++;
            dp = (MT8HubDispatch *)nr_hub_append(stream, &used, MT8_HUB_OP_DISPATCH, sizeof *dp);
            dp->x = 8; dp->y = 1; dp->z = 1; ops++;
        }
        int hrc = -1;
        if (batch && stream && bridge) {
            batch->data = stream; batch->used = used; batch->capacity = 4096;
            batch->op_count = ops; batch->draw_opcode = MT8_HUB_OP_DISPATCH;
            batch->hub_id = 0x140b6df30ull; batch->flags = 0;
            hrc = mt8nr_engine_bridge_record_hub_batch(bridge, 0x2001, batch); // frees batch+stream
        } else {
            if (batch) { free(batch); } if (stream) { free(stream); }
        }
        int c1 = hrc ? hrc : mt8nr_command_end(cmd, err, sizeof err);
        c1 = c1 ?: mt8nr_queue_submit(ctx, cmd, fence, NULL, err, sizeof err);
        int hw = mt8nr_fence_wait(fence, 5000), hf = mt8nr_command_wait_feedback(cmd, 5000);
        const uint32_t *pa2 = (const uint32_t *)mt8nr_buffer_map(bufA, 0, 1024);
        const uint32_t *pb2 = (const uint32_t *)mt8nr_buffer_map(bufB, 0, 1024);
        int hubOk = (brc == MT8NR_OK && bridge && rr == MT8NR_OK && tg1 == MT8NR_OK && tg2 == MT8NR_OK &&
                     c0 == MT8NR_OK && hrc == MT8NR_OK && c1 == MT8NR_OK && hw == MT8NR_OK && hf == MT8NR_OK &&
                     pa2 && pb2);
        for (uint32_t i = 0; pa2 && pb2 && i < 256; i++) {
            if (pa2[i] != 5u + i * 3u || pb2[i] != 14u + i * 3u) hubOk = 0;
        }
        CHECK(hubOk, "engine-hub-batch-compute hrc=%d fill0=%u add0=%u ops=%u", hrc,
              pa2 ? pa2[0] : 0u, pb2 ? pb2[0] : 0u, ops);
        if (pa2) mt8nr_buffer_unmap(bufA);
        if (pb2) mt8nr_buffer_unmap(bufB);
        // Graphics hub batch: bind pipeline + viewport + scissor + draw into active render pass.
        {
            int g0 = mt8nr_command_begin(cmd, err, sizeof err);
            g0 = g0 ?: mt8nr_cmd_begin_render_pass(cmd, rt_draw, err, sizeof err);
            MT8HubBatch *gb = (MT8HubBatch *)calloc(1, sizeof *gb);
            uint8_t *gs = (uint8_t *)calloc(1, 1024);
            uint32_t gu = 0, gops = 0;
            MT8HubBindPipeline *gbp = (MT8HubBindPipeline *)nr_hub_append(gs, &gu, MT8_HUB_OP_BIND_PIPELINE, sizeof *gbp);
            gbp->bind_point = 0; gbp->pipeline = 0x3003; gops++;
            MT8HubSetViewport *gvp = (MT8HubSetViewport *)nr_hub_append(gs, &gu, MT8_HUB_OP_SET_VIEWPORT, sizeof *gvp);
            gvp->first = 0; gvp->count = 1; gvp->viewports[0] = (MT8HubViewport){0, 0, 16, 16, 0, 1}; gops++;
            MT8HubSetScissor *gsc = (MT8HubSetScissor *)nr_hub_append(gs, &gu, MT8_HUB_OP_SET_SCISSOR, sizeof *gsc);
            gsc->first = 0; gsc->count = 1; gsc->scissors[0] = (MT8HubRect2D){0, 0, 16, 16}; gops++;
            MT8HubDraw *gdr = (MT8HubDraw *)nr_hub_append(gs, &gu, MT8_HUB_OP_DRAW, sizeof *gdr);
            gdr->vertex_count = 3; gdr->instance_count = 1; gops++;
            gb->data = gs; gb->used = gu; gb->capacity = 1024; gb->op_count = gops;
            gb->draw_opcode = MT8_HUB_OP_DRAW; gb->hub_id = 0x140b68ad0ull;
            int grc = mt8nr_engine_bridge_record_hub_batch(bridge, 0x2001, gb);
            int g1 = grc ? grc : mt8nr_cmd_end_render_pass(cmd);
            g1 = g1 ?: mt8nr_cmd_copy_image_to_buffer(cmd, color, 0, 0, readback, 0, 16, 16, 64);
            g1 = g1 ?: mt8nr_command_end(cmd, err, sizeof err);
            g1 = g1 ?: mt8nr_queue_submit(ctx, cmd, fence, NULL, err, sizeof err);
            int gw = mt8nr_fence_wait(fence, 5000), gf = mt8nr_command_wait_feedback(cmd, 5000);
            const uint8_t *gpx = (const uint8_t *)mt8nr_buffer_map(readback, 0, 16 * 16 * 4);
            int gok = (g0 == MT8NR_OK && grc == MT8NR_OK && g1 == MT8NR_OK && gw == MT8NR_OK && gf == MT8NR_OK &&
                       gpx && abs((int)gpx[0] - 51) <= 2 && abs((int)gpx[1] - 102) <= 2 &&
                       abs((int)gpx[2] - 153) <= 2 && abs((int)gpx[3] - 255) <= 1);
            CHECK(gok, "engine-hub-batch-graphics grc=%d pixel=%u,%u,%u,%u", grc,
                  gpx ? gpx[0] : 0u, gpx ? gpx[1] : 0u, gpx ? gpx[2] : 0u, gpx ? gpx[3] : 0u);
            if (gpx) mt8nr_buffer_unmap(readback);
        }
        if (bridge) {
            MT8HubBatch *bad = (MT8HubBatch *)calloc(1, sizeof *bad);
            uint8_t *bs2 = (uint8_t *)calloc(1, 128);
            uint32_t bu = 0;
            MT8HubStencilMask *sm = (MT8HubStencilMask *)nr_hub_append(bs2, &bu, MT8_HUB_OP_SET_STENCIL_COMPARE_MASK, sizeof *sm);
            sm->value = 1;
            bad->data = bs2; bad->used = bu; bad->capacity = 128; bad->op_count = 1;
            int badrc = mt8nr_engine_bridge_record_hub_batch(bridge, 0x2001, bad);
            CHECK(badrc != 0, "engine-hub-batch-unsupported rejected rc=%d", badrc);
            mt8nr_engine_bridge_destroy(bridge);
        }
    }

    // MetalFX spatial scaling test (native MTL4FXSpatialScaler).
    MT8NRImage fxIn = NULL, fxOut = NULL;
    MT8NRBuffer fxBits = NULL;
    MT8NRMetalFXSpatial fx = NULL;
    int fxOk = 0, fxTried = 0;
    MT8NRImageDesc fid; memset(&fid, 0, sizeof fid);
    fid.width = 8; fid.height = 8; fid.depth = 1; fid.mip_levels = 1; fid.array_layers = 1;
    fid.format = MT8NR_FMT_R8G8B8A8_UNORM;
    fid.usage = MT8NR_IMG_SAMPLED | MT8NR_IMG_STORAGE | MT8NR_IMG_COLOR_ATTACHMENT | MT8NR_IMG_TRANSFER_DST | MT8NR_IMG_TRANSFER_SRC;
    fid.storage = MT8NR_STORAGE_SHARED; fid.label = "fx-in";
    int irc1 = mt8nr_image_create_bound(ctx, &fid, &fxIn, err, sizeof err);
    fid.width = 16; fid.height = 16; fid.storage = MT8NR_STORAGE_PRIVATE; fid.label = "fx-out";
    int irc2 = mt8nr_image_create_bound(ctx, &fid, &fxOut, err, sizeof err);
    mt8nr_buffer_create_bound(ctx, 16 * 16 * 4, MT8NR_BUF_TRANSFER_DST, MT8NR_STORAGE_SHARED, NULL, "fx-rb", &fxBits, err, sizeof err);
    int frcCreate = mt8nr_metalfx_spatial_create(ctx, MT8NR_FMT_R8G8B8A8_UNORM, MT8NR_FMT_R8G8B8A8_UNORM,
                                                  8, 8, 16, 16, 1, &fx, err, sizeof err);
    if (frcCreate == MT8NR_OK && fx && fxIn && fxOut && fxBits) {
        fxTried = 1;
        // Upload 8x8 checkerboard source, then run MetalFX spatial scaler.
        MT8NRBuffer src = NULL;
        mt8nr_buffer_create_bound(ctx, 8 * 8 * 4, MT8NR_BUF_TRANSFER_SRC, MT8NR_STORAGE_SHARED, NULL, "fx-src", &src, err, sizeof err);
        uint8_t *sb = src ? (uint8_t *)mt8nr_buffer_map(src, 0, 256) : NULL;
        if (sb) {
            for (int i = 0; i < 64; i++) {
                int on = ((i & 1) ^ ((i >> 3) & 1)) ? 1 : 0;
                sb[i * 4 + 0] = on ? 240 : 20; sb[i * 4 + 1] = on ? 200 : 40;
                sb[i * 4 + 2] = on ? 160 : 60; sb[i * 4 + 3] = 255;
            }
        }
        mt8nr_buffer_unmap(src);
        int c1 = mt8nr_command_begin(cmd, err, sizeof err);
        c1 = c1 ?: mt8nr_cmd_copy_buffer_to_image(cmd, src, 0, fxIn, 0, 0, 8, 8, 32);
        c1 = c1 ?: mt8nr_command_end(cmd, err, sizeof err);
        c1 = c1 ?: mt8nr_queue_submit(ctx, cmd, fence, NULL, err, sizeof err);
        mt8nr_fence_wait(fence, 5000); mt8nr_command_wait_feedback(cmd, 5000);
        int c2 = mt8nr_command_begin(cmd, err, sizeof err);
        c2 = c2 ?: mt8nr_metalfx_spatial_encode(fx, cmd, fxIn, fxOut, err, sizeof err);
        c2 = c2 ?: mt8nr_cmd_copy_image_to_buffer(cmd, fxOut, 0, 0, fxBits, 0, 16, 16, 64);
        c2 = c2 ?: mt8nr_command_end(cmd, err, sizeof err);
        c2 = c2 ?: mt8nr_queue_submit(ctx, cmd, fence, NULL, err, sizeof err);
        int w2 = mt8nr_fence_wait(fence, 5000), f2 = mt8nr_command_wait_feedback(cmd, 5000);
        const uint8_t *fb = (const uint8_t *)mt8nr_buffer_map(fxBits, 0, 1024);
        int nonblack = 0, nonuniform = 0;
        if (fb) {
            for (int i = 0; i < 16 * 16; i++) {
                if (fb[i * 4] || fb[i * 4 + 1] || fb[i * 4 + 2]) nonblack++;
                if (i && memcmp(fb + i * 4, fb, 3) != 0) nonuniform = 1;
            }
        }
        fxOk = (c1 == 0 && c2 == 0 && w2 == 0 && f2 == 0 && nonblack > 0 && nonuniform);
        printf("[MT8-NATIVE-RENDERER] INFO metalfx input=8x8 output=16x16 nonblack=%d nonuniform=%d c1=%d c2=%d w2=%d f2=%d\n",
               nonblack, nonuniform, c1, c2, w2, f2);
        mt8nr_buffer_unmap(fxBits);
        if (src) mt8nr_buffer_destroy(src);
    } else {
        printf("[MT8-NATIVE-RENDERER] INFO metalfx-create rc=%d err=%s\n", frcCreate, err);
    }
    if (fxTried) CHECK(fxOk, "metalfx-spatial-encode 8x8->16x16");
    if (fx) mt8nr_metalfx_spatial_destroy(fx);
    if (fxIn) mt8nr_image_destroy(fxIn);
    if (fxOut) mt8nr_image_destroy(fxOut);
    if (fxBits) mt8nr_buffer_destroy(fxBits);

    // Registry / lifecycle accounting.
    MT8NRRegistryStats st;
    int src = mt8nr_context_registry_stats(ctx, &st);
    CHECK(src == MT8NR_OK && st.committed_commands >= 3 && st.bind_updates >= 3 && st.timestamp_frequency_hz > 0,
          "registry-stats committed=%llu retired=%llu bind_updates=%llu live=%llu rejected=%llu hz=%llu",
          (unsigned long long)st.committed_commands, (unsigned long long)st.retired_total,
          (unsigned long long)st.bind_updates, (unsigned long long)st.live_total,
          (unsigned long long)st.rejected_invalid_handles, (unsigned long long)st.timestamp_frequency_hz);

    // Cleanup (completion-safe retirement path included by destroying after feedback).
    mt8nr_command_destroy(cmd);
    mt8nr_command_pool_destroy(cmdpool);
    mt8nr_timestamp_pool_destroy(tsp);
    mt8nr_fence_destroy(fence);
    mt8nr_render_target_destroy(rt_clear);
    mt8nr_render_target_destroy(rt_draw);
    mt8nr_image_view_destroy(view);
    mt8nr_image_destroy(color);
    mt8nr_pipeline_destroy(p_fill); mt8nr_pipeline_destroy(p_add); mt8nr_pipeline_destroy(p_gfx);
    mt8nr_descriptor_set_free(set_fill); mt8nr_descriptor_set_free(set_add);
    mt8nr_descriptor_pool_destroy(dpool);
    mt8nr_pipeline_layout_destroy(pl_fill); mt8nr_pipeline_layout_destroy(pl_add); mt8nr_pipeline_layout_destroy(pl_gfx);
    mt8nr_descriptor_layout_destroy(dl_fill); mt8nr_descriptor_layout_destroy(dl_add); mt8nr_descriptor_layout_destroy(dl_empty);
    mt8nr_buffer_destroy(bufA); mt8nr_buffer_destroy(bufB); mt8nr_buffer_destroy(readback);
    mt8nr_shader_module_destroy(m_fill); mt8nr_shader_module_destroy(m_add);
    mt8nr_shader_module_destroy(m_vs); mt8nr_shader_module_destroy(m_fs);
    mt8nr_shader_library_destroy(lib);
    MT8NRRegistryStats post;
    int prcs = mt8nr_context_registry_stats(ctx, &post);
    CHECK(prcs == MT8NR_OK && post.live_total == 0,
          "registry-after-cleanup live_total=%llu retired=%llu pending=%llu mem=%llu buf=%llu img=%llu view=%llu samp=%llu lib=%llu mod=%llu pipe=%llu dl=%llu pl=%llu dpool=%llu dset=%llu cpool=%llu cmd=%llu fence=%llu sem=%llu ts=%llu rt=%llu surf=%llu swap=%llu mfx=%llu rej=%llu",
          (unsigned long long)post.live_total, (unsigned long long)post.retired_total, (unsigned long long)post.destroy_pending,
          (unsigned long long)post.live_memories, (unsigned long long)post.live_buffers, (unsigned long long)post.live_images,
          (unsigned long long)post.live_image_views, (unsigned long long)post.live_samplers, (unsigned long long)post.live_shader_libraries,
          (unsigned long long)post.live_shader_modules, (unsigned long long)post.live_pipelines, (unsigned long long)post.live_descriptor_layouts,
          (unsigned long long)post.live_pipeline_layouts, (unsigned long long)post.live_descriptor_pools, (unsigned long long)post.live_descriptor_sets,
          (unsigned long long)post.live_command_pools, (unsigned long long)post.live_commands, (unsigned long long)post.live_fences,
          (unsigned long long)post.live_semaphores, (unsigned long long)post.live_timestamp_pools, (unsigned long long)post.live_render_targets,
          (unsigned long long)post.live_surfaces, (unsigned long long)post.live_swapchains, (unsigned long long)post.live_metalfx,
          (unsigned long long)post.rejected_invalid_handles);
    return g_failures ? -1 : 0;
}

int mt8nr_selftest_run(void) {
    g_checks = 0; g_failures = 0;
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("[MT8-NATIVE-RENDERER] begin native Metal 4 renderer selftest\n");
    char name[128] = {0}, err[256] = {0};
    MT8NRContext ctx = NULL;
    uint64_t workingSet = 0; uint32_t metal4 = 0;
    int rc = mt8nr_context_create(&ctx, name, sizeof name, &workingSet, &metal4, err, sizeof err);
    CHECK(rc == MT8NR_OK && ctx != NULL && metal4 == 1,
          "context-create rc=%d device=%s metal4=%u working_set_mb=%.0f err=%s",
          rc, name, metal4, (double)workingSet / (1024.0 * 1024.0), err);
    if (!ctx) return 1;
    uint64_t hz = mt8nr_context_timestamp_frequency(ctx);
    double period = mt8nr_context_timestamp_period_ns(ctx);
    uint64_t sparsePage = mt8nr_sparse_page_size(ctx);
    printf("[MT8-NATIVE-RENDERER] INFO timestamp_hz=%llu period_ns=%.4f sparse_page=%llu device=%p queue=%p\n",
           (unsigned long long)hz, period, (unsigned long long)sparsePage,
           mt8nr_context_device(ctx), mt8nr_context_queue(ctx));
    CHECK(hz > 0 && period > 0 && sparsePage > 0 && mt8nr_context_device(ctx) && mt8nr_context_queue(ctx) && mt8nr_context_residency(ctx),
          "device-capabilities timestamp_hz=%llu sparse_page=%llu residency=%p", (unsigned long long)hz, (unsigned long long)sparsePage, mt8nr_context_residency(ctx));

    // B6 hardware RT subsystem attached to the renderer's own device/queue/residency.
    {
        MT8RTContext rtctx = NULL;
        MT8RTContextDesc rtcd; memset(&rtcd, 0, sizeof rtcd);
        rtcd.struct_size = (uint32_t)sizeof rtcd;
        rtcd.flags = MT8_RT_CONTEXT_ATTACH_DEVICE | MT8_RT_CONTEXT_ATTACH_QUEUE | MT8_RT_CONTEXT_SHARED_RESIDENCY;
        rtcd.device = mt8nr_context_device(ctx);
        rtcd.queue = mt8nr_context_queue(ctx);
        rtcd.residency_set = mt8nr_context_residency(ctx);
        rtcd.label = "renderer-shared-rt";
        char rterr[160] = {0};
        int rtrc = mt8_rt_context_create(&rtctx, &rtcd, rterr, sizeof rterr);
        MT8RTContextInfo rti; memset(&rti, 0, sizeof rti);
        int rtq = (rtrc == MT8_RT_OK && rtctx) ? mt8_rt_context_query(rtctx, &rti) : -1;
        uint64_t rtHz = 0;
        if (rtctx) mt8_rt_context_timestamp_frequency(rtctx, &rtHz);
        int rtOk = (rtrc == MT8_RT_OK && rtctx && rtq == MT8_RT_OK && rti.supports_metal4 &&
                    rti.supports_raytracing && rti.owns_queue == 0 && rti.owns_residency == 0 &&
                    rti.queue_is_attached && rtHz == hz);
        CHECK(rtOk, "rt-shared-context rc=%d query=%d raytracing=%u metal4=%u owns_queue=%u owns_residency=%u attached=%u/%u hz=%llu err=%s",
              rtrc, rtq, rti.supports_raytracing, rti.supports_metal4, rti.owns_queue, rti.owns_residency,
              rti.queue_is_attached, rti.residency_is_attached, (unsigned long long)rtHz, rterr);
        if (rtctx) mt8_rt_context_destroy(rtctx);
    }

    // Placement memory + bound buffer lifecycle smoke.
    MT8NRMemory mem = NULL;
    rc = mt8nr_memory_create(ctx, 1024 * 1024, 1, "selftest-heap", &mem, err, sizeof err);
    MT8NRBufferDesc bd; memset(&bd, 0, sizeof bd);
    bd.size = 4096; bd.usage = MT8NR_BUF_STORAGE; bd.storage = MT8NR_STORAGE_PRIVATE; bd.label = "heap-buf";
    MT8NRMemoryRequirements req; memset(&req, 0, sizeof req);
    int prc = mt8nr_buffer_plan(ctx, &bd, &req);
    MT8NRBuffer hbuf = NULL;
    int bc = (rc == MT8NR_OK && mem) ? mt8nr_buffer_create(ctx, &bd, &hbuf, err, sizeof err) : -1;
    int bindc = (bc == MT8NR_OK && hbuf) ? mt8nr_buffer_bind_memory(hbuf, mem, 0, err, sizeof err) : -1;
    CHECK(rc == MT8NR_OK && prc == MT8NR_OK && bc == MT8NR_OK && bindc == MT8NR_OK && hbuf != NULL,
          "placement-memory heap=%p buffer=%p plan_size=%llu bind=%d", mem, hbuf, (unsigned long long)req.size, bindc);
    if (hbuf) mt8nr_buffer_destroy(hbuf);
    if (mem) mt8nr_memory_destroy(mem);

    // AOT manifest + captured SPIR-V pipeline creation (real retail AOT metallibs).
    const char *aotDir = getenv("MT8_NR_AOT_DIR");
    if (aotDir && *aotDir) {
        char aerr[256] = {0};
        int arc = mt8nr_context_set_aot_path(ctx, aotDir, aerr, sizeof aerr);
        uint32_t targets = 0, pipelines = 0, loaded = 0;
        mt8nr_context_aot_stats(ctx, &targets, &pipelines, &loaded, aerr, sizeof aerr);
        int aotOk = (arc == MT8NR_OK && targets > 0);
        char chosen[128] = {0};
        int aotBindings = -1;
        const char *capDir = getenv("MT8_NR_CAPTURE_DIR");
        if (aotOk && capDir && *capDir) {
            NSArray<NSString *> *files = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(capDir) error:NULL];
            for (NSString *file in files) {
                if (![file hasSuffix:@".spv"]) continue;
                NSString *path = [NSString stringWithFormat:@"%s/%@", capDir, file];
                NSData *spv = [NSData dataWithContentsOfFile:path];
                if (!spv || spv.length < 20) continue;
                MT8NRShaderModule mod = NULL;
                int mrc = mt8nr_shader_module_create_from_spirv(ctx, spv.bytes, spv.length, "main",
                                                                  file.UTF8String, &mod, aerr, sizeof aerr);
                if (mrc != MT8NR_OK || !mod) continue;
                MT8NRPipelineLayout apl = NULL;
                int lrc = mt8nr_pipeline_layout_create(ctx, NULL, 0, NULL, 0, "aot-pl", &apl, aerr, sizeof aerr);
                MT8NRPipeline api = NULL;
                int prc = (lrc == MT8NR_OK && apl) ? mt8nr_compute_pipeline_create(ctx, apl, mod, NULL, "aot-pipe", &api, aerr, sizeof aerr) : -1;
                if (prc == MT8NR_OK && api) {
                    snprintf(chosen, sizeof chosen, "%s", file.UTF8String);
                    aotBindings = 1;
                    mt8nr_pipeline_destroy(api);
                }
                if (apl) mt8nr_pipeline_layout_destroy(apl);
                mt8nr_shader_module_destroy(mod);
                if (aotBindings == 1) break;
            }
        }
        // Negative path: unknown SPIR-V must be rejected as unsupported.
        unsigned char fake[64]; memset(fake, 0xA5, sizeof fake);
        MT8NRShaderModule bad = NULL;
        int brc = mt8nr_shader_module_create_from_spirv(ctx, fake, sizeof fake, "main", "fake-spv", &bad, aerr, sizeof aerr);
        int negOk = (brc == MT8NR_ERR_UNSUPPORTED && bad == NULL);
        CHECK(aotOk && aotBindings == 1 && negOk,
              "aot-manifest-pipeline targets=%u accepted=%u loaded=%u spv=%s neg_rc=%d",
              targets, pipelines, loaded, chosen[0] ? chosen : "(none)", brc);
    }

    if (run_compute_and_render(ctx) != 0) g_failures++;
    mt8nr_context_destroy(ctx);
    printf("selftest %s checks=%d failures=%d\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    fflush(stdout);
    return g_failures ? 1 : 0;
}

#ifndef MT8_NR_NO_MAIN
int main(void) {
    @autoreleasepool { return mt8nr_selftest_run(); }
}
#endif
