// MT8 native engine ray-tracing bridge selftest (V14A168 B6 engine integration).
// GPU-validates MT8NativeRTEngine on top of the B6 MT8NativeRT core:
//   * engine context standalone + attached to shared device/queue/residency
//   * RT pipeline token registry (descriptor create + external register, linked
//     intersection/callable/private functions, dynamic/legacy linking, handles)
//   * acceleration-structure token registry with context-monotonic generations,
//     token replacement, completion-safe in-flight retire / reap / feedback
//   * native SBT tables: raygen/miss/hit/callable records from function handles
//     and opaque signatures, device-span binding, strict region validation,
//     table-defaults mode, metadata ring, per-raygen table overrides
//   * direct / threadgroups / GPU-driven indirect traces on caller encoders,
//     bridged argument table + RT argtable paths, stateless plain-kernel trace
//   * callback-style engine trace entry point + MT8HubSbtRegion ABI compatibility
//   * full teardown (engine live tokens/tables=0, RT live_total=0, shared
//     residency allocationCount=0)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../../runtime/native/renderer/MT8NativeRTEngine.h"
#include "../../runtime/native/MT8NativeHubBatch.h"

static int gChecks = 0;
static int gFails = 0;

static int expect(BOOL cond, const char *fmt, ...) {
    char buf[1400];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (cond) {
        printf("[MT8-NATIVE-RT-ENGINE] PASS %s\n", buf);
        gChecks++;
        return 1;
    }
    printf("[MT8-NATIVE-RT-ENGINE] FAIL %s\n", buf);
    gFails++;
    gChecks++;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Runtime MSL                                                                */
/* ------------------------------------------------------------------------- */
static const char *kEngineMSL =
    "#include <metal_stdlib>\n"
    "#include <metal_raytracing>\n"
    "using namespace metal;\n"
    "using namespace metal::raytracing;\n"
    "\n"
    "struct EngineRay {\n"
    "    packed_float3 origin; float min_distance;\n"
    "    packed_float3 direction; float max_distance;\n"
    "    uint callable_index; uint miss_index;\n"
    "};\n"
    "struct EngineHit {\n"
    "    ulong meta_raygen_user;\n"
    "    ulong meta_hit_userdata;\n"
    "    uint type; uint primitive_id; uint geometry_id; uint instance_id;\n"
    "    float distance; float bary_x; float bary_y; float callable_value;\n"
    "    float miss_value; float padf0; float padf1; float padf2;\n"
    "    uint front_facing; uint user_instance_id;\n"
    "    uint meta_magic; uint meta_raygen_index;\n"
    "    uint meta_hit_base; uint meta_hit_count;\n"
    "    uint meta_callable_base; uint meta_callable_count;\n"
    "    uint meta_miss_base; uint meta_miss_count;\n"
    "    uint meta_hit_entries; uint meta_miss_entries;\n"
    "};\n"
    "struct SbtRegionRecord {\n"
    "    ulong device_address; ulong stride; ulong size;\n"
    "    uint base_record; uint record_count; uint mode; uint source;\n"
    "    uint r0; uint r1;\n"
    "};\n"
    "struct SbtMeta {\n"
    "    uint magic; uint version; uint pipeline_generation; uint sbt_generation;\n"
    "    uint raygen_index; uint hit_table_entries; uint callable_table_entries; uint miss_table_entries;\n"
    "    ulong raygen_user_data; ulong pipeline_token; ulong reserved0;\n"
    "    SbtRegionRecord regions[4];\n"
    "    ulong reserved1;\n"
    "    ulong record_user_data[784];\n"
    "};\n"
    "\n"
    "kernel void rt_engine_trace(instance_acceleration_structure scene [[buffer(0)]],\n"
    "                            intersection_function_table<triangle_data, instancing> ift [[buffer(1)]],\n"
    "                            visible_function_table<float(float)> callables [[buffer(2)]],\n"
    "                            visible_function_table<float()> misses [[buffer(3)]],\n"
    "                            const device EngineRay *rays [[buffer(4)]],\n"
    "                            device EngineHit *out [[buffer(5)]],\n"
    "                            constant uint &ray_count [[buffer(6)]],\n"
    "                            constant SbtMeta *meta [[buffer(7)]],\n"
    "                            uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid >= ray_count) return;\n"
    "    EngineRay ry = rays[tid];\n"
    "    ray r(float3(ry.origin), float3(ry.direction), ry.min_distance, ry.max_distance);\n"
    "    intersector<triangle_data, instancing> isect;\n"
    "    auto res = isect.intersect(r, scene, ift);\n"
    "    EngineHit o = {};\n"
    "    o.type = (res.type == intersection_type::triangle) ? 1u : 0u;\n"
    "    o.primitive_id = res.primitive_id;\n"
    "    o.geometry_id = res.geometry_id;\n"
    "    o.instance_id = res.instance_id;\n"
    "    o.distance = res.distance;\n"
    "    o.bary_x = res.triangle_barycentric_coord.x;\n"
    "    o.bary_y = res.triangle_barycentric_coord.y;\n"
    "    o.callable_value = (ry.callable_index < 2u) ? callables[ry.callable_index](3.0f) : -1.0f;\n"
    "    o.miss_value = (ry.miss_index < 2u) ? misses[ry.miss_index]() : -1.0f;\n"
    "    o.front_facing = res.triangle_front_facing ? 1u : 0u;\n"
    "    o.user_instance_id = res.user_instance_id;\n"
    "    o.meta_magic = meta->magic;\n"
    "    o.meta_raygen_index = meta->raygen_index;\n"
    "    o.meta_raygen_user = meta->raygen_user_data;\n"
    "    o.meta_hit_base = meta->regions[2].base_record;\n"
    "    o.meta_hit_count = meta->regions[2].record_count;\n"
    "    o.meta_callable_base = meta->regions[3].base_record;\n"
    "    o.meta_callable_count = meta->regions[3].record_count;\n"
    "    o.meta_miss_base = meta->regions[1].base_record;\n"
    "    o.meta_miss_count = meta->regions[1].record_count;\n"
    "    o.meta_hit_entries = meta->hit_table_entries;\n"
    "    o.meta_miss_entries = meta->miss_table_entries;\n"
    "    uint hit_slot = meta->regions[2].base_record + res.geometry_id + res.primitive_id;\n"
    "    if (hit_slot < 128u) o.meta_hit_userdata = meta->record_user_data[144u + hit_slot];\n"
    "    out[tid] = o;\n"
    "}\n"
    "\n"
    "[[intersection(triangle, triangle_data, instancing)]]\n"
    "bool hit_reject(uint primitive_id [[primitive_id]], uint geometry_id [[geometry_id]],\n"
    "                float2 bary [[barycentric_coord]], bool front_facing [[front_facing]],\n"
    "                uint instance_id [[instance_id]])\n"
    "{ return false; }\n"
    "[[intersection(triangle, triangle_data, instancing)]]\n"
    "bool hit_pass(uint primitive_id [[primitive_id]], uint geometry_id [[geometry_id]],\n"
    "              float2 bary [[barycentric_coord]], bool front_facing [[front_facing]],\n"
    "              uint instance_id [[instance_id]])\n"
    "{ return true; }\n"
    "[[visible]] float callable_double(float x) { return x * 2.0f; }\n"
    "[[visible]] float callable_offset(float x) { return x + 10.0f; }\n"
    "[[visible]] float miss_none() { return 0.0f; }\n"
    "[[visible]] float miss_alt() { return 42.0f; }\n"
    "[[visible]] float engine_private_helper(float x) { return x + 1.0f; }\n"
    "\n"
    "kernel void rt_plain_trace(instance_acceleration_structure scene [[buffer(0)]],\n"
    "                           const device EngineRay *rays [[buffer(1)]],\n"
    "                           device EngineHit *out [[buffer(2)]],\n"
    "                           constant uint &ray_count [[buffer(3)]],\n"
    "                           uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid >= ray_count) return;\n"
    "    EngineRay ry = rays[tid];\n"
    "    ray r(float3(ry.origin), float3(ry.direction), ry.min_distance, ry.max_distance);\n"
    "    intersector<triangle_data, instancing> isect;\n"
    "    auto res = isect.intersect(r, scene);\n"
    "    EngineHit o = {};\n"
    "    o.type = (res.type == intersection_type::triangle) ? 1u : 0u;\n"
    "    o.primitive_id = res.primitive_id;\n"
    "    o.geometry_id = res.geometry_id;\n"
    "    o.instance_id = res.instance_id;\n"
    "    o.distance = res.distance;\n"
    "    o.user_instance_id = res.user_instance_id;\n"
    "    o.callable_value = -2.0f;\n"
    "    o.miss_value = -2.0f;\n"
    "    o.meta_magic = 0xDEADBEEFu;\n"
    "    out[tid] = o;\n"
    "}\n"
    "\n"
    "kernel void spin_kernel(device uint *counter [[buffer(0)]],\n"
    "                        constant uint &iters [[buffer(1)]],\n"
    "                        uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint acc = 0;\n"
    "    for (uint i = 0; i < iters; i++) {\n"
    "        acc += (i ^ tid) & 0xFFu;\n"
    "    }\n"
    "    if (acc == 0xFFFFFFFFu) counter[0] = acc;\n"
    "    counter[1 + tid] = acc;\n"
    "}\n";

static const char *kNoopMTLMSL = "kernel void noop_kernel(device uint *p [[buffer(0)]], uint tid [[thread_position_in_grid]]) { p[tid] = tid; }\n";

/* ------------------------------------------------------------------------- */
/* ABI mirror structs                                                         */
/* ------------------------------------------------------------------------- */
typedef struct { float x, y, z; } V3;
typedef struct {
    V3 origin; float min_distance;
    V3 direction; float max_distance;
    uint32_t callable_index; uint32_t miss_index;
} EngineRay;
typedef struct {
    uint64_t meta_raygen_user;
    uint64_t meta_hit_userdata;
    uint32_t type, primitive_id, geometry_id, instance_id;
    float distance, bary_x, bary_y, callable_value;
    float miss_value, padf0, padf1, padf2;
    uint32_t front_facing, user_instance_id;
    uint32_t meta_magic, meta_raygen_index;
    uint32_t meta_hit_base, meta_hit_count;
    uint32_t meta_callable_base, meta_callable_count;
    uint32_t meta_miss_base, meta_miss_count;
    uint32_t meta_hit_entries, meta_miss_entries;
} EngineHit;
_Static_assert(sizeof(EngineRay) == 40, "EngineRay must be 40 bytes");
_Static_assert(sizeof(EngineHit) == 112, "EngineHit must be 112 bytes");
_Static_assert(offsetof(EngineHit, meta_hit_userdata) == 8, "EngineHit.meta_hit_userdata offset");

static NSMutableArray<id<MTLBuffer>> *gResident = nil;
static NSMutableArray<id<MTL4CommandAllocator>> *gAllocs = nil;

static BOOL nearf(float v, float e, float tol) { return isfinite(v) && fabsf(v - e) <= tol; }

static id<MTLBuffer> make_shared(id<MTLDevice> dev, const void *bytes, NSUInteger len) {
    if (bytes) return [dev newBufferWithBytes:bytes length:len options:MTLResourceStorageModeShared];
    return [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> resident_buf(MT8RTContext rt, id<MTLDevice> dev, const void *bytes, NSUInteger len,
                                  const char *label, char *err, size_t errCap) {
    id<MTLBuffer> b = make_shared(dev, bytes, len);
    if (!b) { snprintf(err, errCap, "buffer alloc failed: %s", label); return nil; }
    b.label = @(label);
    int rc = mt8_rt_context_add_resident_buffer(rt, (__bridge void *)b, err, errCap);
    if (rc != MT8_RT_OK) return nil;
    [gResident addObject:b];
    return b;
}

static id<MTL4CommandBuffer> te_cb_begin(id<MTLDevice> dev, id<MTLResidencySet> rs) {
    id<MTL4CommandAllocator> a = [dev newCommandAllocator];
    [gAllocs addObject:a];
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    [cb beginCommandBufferWithAllocator:a];
    if (rs) [cb useResidencySet:rs];
    return cb;
}

static int te_submit_wait(MT8NRteContext te, id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb,
                          MT8RTFence fence, const char *label, double *outStart, double *outEnd,
                          uint64_t *outSerial, int *outFeedbackReady, char *err, size_t errCap) {
    (void)queue;
    MT8RTContext rt = mt8nr_rtengine_context_rt(te);
    uint64_t fv = 0, serial = 0;
    if (outFeedbackReady) *outFeedbackReady = 0;
    int rc = mt8_rt_context_submit(rt, (__bridge void *)cb, fence, label, &fv, &serial, err, errCap);
    if (rc != MT8_RT_OK) return rc;
    rc = mt8nr_rtengine_wait_serial(te, serial, 20000, err, errCap);
    if (rc != MT8NRE_OK) return rc;
    if (fence) {
        int frc = mt8_rt_fence_wait(fence, fv, 20000);
        if (frc != MT8_RT_OK) { snprintf(err, errCap, "fence wait failed for '%s' (rc=%d)", label, frc); return frc; }
    }
    double gs = 0, ge = 0;
    int frc = MT8NRE_NOT_READY;
    for (int i = 0; i < 400; i++) {
        char ferr[256]; ferr[0] = 0;
        frc = mt8nr_rtengine_commit_feedback(te, serial, &gs, &ge, ferr, sizeof(ferr));
        if (frc != MT8NRE_NOT_READY) break;
        usleep(1000);
    }
    if (outFeedbackReady) *outFeedbackReady = (frc == MT8NRE_OK) ? 1 : 0;
    if (outStart) *outStart = gs;
    if (outEnd) *outEnd = ge;
    if (outSerial) *outSerial = serial;
    if (frc != MT8NRE_OK) {
        snprintf(err, errCap, "commit feedback unavailable for '%s' serial %llu (rc=%d)", label, (unsigned long long)serial, frc);
        return frc;
    }
    return MT8NRE_OK;
}

static int te_commit_note(MT8NRteContext te, id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> cb,
                          uint64_t *outSerial, char *err, size_t errCap) {
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    id<MTL4CommandBuffer> bufs[1] = { cb };
    @try {
        [queue commit:bufs count:1 options:opts];
    } @catch (NSException *ex) {
        snprintf(err, errCap, "queue commit raised: %s", ex.reason.UTF8String ?: "exception");
        return MT8NRE_ERR_METAL;
    }
    return mt8nr_rtengine_note_commit(te, outSerial, err, errCap);
}

typedef struct {
    int willCalls;
    int didCalls;
    int willRet;
    int lastRc;
    uint64_t lastSeq;
} CbState;

static int cb_will(void *user, const MT8NRteEngineTraceCall *call) {
    (void)call;
    CbState *s = (CbState *)user;
    s->willCalls++;
    return s->willRet;
}

static void cb_did(void *user, const MT8NRteEngineTraceCall *call, const MT8NRteTraceResult *result, int rc) {
    (void)call;
    CbState *s = (CbState *)user;
    s->didCalls++;
    s->lastRc = rc;
    if (result) s->lastSeq = result->trace_sequence;
}

static EngineRay make_ray(float ox, float oy, float oz, float dx, float dy, float dz, uint32_t ci, uint32_t mi) {
    EngineRay r;
    r.origin.x = ox; r.origin.y = oy; r.origin.z = oz; r.min_distance = 0.001f;
    r.direction.x = dx; r.direction.y = dy; r.direction.z = dz; r.max_distance = 100.0f;
    r.callable_index = ci; r.miss_index = mi;
    return r;
}

/* Expected results of the 4-ray engine scene against table A (hit[0]=reject,
 * hit[1]=pass), instance user_id 77, non-opaque BLAS (near tri z=0 geom0,
 * far tri z=3 x∈[4,6] geom1). */
static BOOL check_scene_results(const EngineHit *h, BOOL ray0ShouldHit, const char *tag) {
    if (!h) return NO;
    const uint32_t kMagic = MT8NRE_SBT_METADATA_MAGIC;
    BOOL r0 = ray0ShouldHit ? (h[0].type == 1 && nearf(h[0].distance, 1.0f, 1e-4f) && h[0].geometry_id == 0 && h[0].user_instance_id == 77)
                            : (h[0].type == 0);
    BOOL r1 = (h[1].type == 1 && nearf(h[1].distance, 4.0f, 1e-4f) && h[1].geometry_id == 1 && h[1].primitive_id == 0 &&
               h[1].instance_id == 0 && h[1].user_instance_id == 77);
    BOOL r2 = (h[2].type == 0);
    BOOL r3 = (h[3].type == 0);
    BOOL callables = nearf(h[0].callable_value, 6.0f, 1e-5f) && nearf(h[1].callable_value, 13.0f, 1e-5f) &&
                     nearf(h[2].callable_value, 13.0f, 1e-5f) && nearf(h[3].callable_value, 6.0f, 1e-5f);
    BOOL misses = nearf(h[0].miss_value, 42.0f, 1e-5f) && nearf(h[1].miss_value, 0.0f, 1e-5f) &&
                  nearf(h[2].miss_value, 42.0f, 1e-5f) && nearf(h[3].miss_value, 0.0f, 1e-5f);
    BOOL metas = h[0].meta_magic == kMagic && h[1].meta_magic == kMagic && h[2].meta_magic == kMagic &&
                 h[3].meta_magic == kMagic && h[0].meta_hit_entries >= 4;
    if (!(r0 && r1 && r2 && r3 && callables && misses && metas)) {
        printf("[MT8-NATIVE-RT-ENGINE] INFO mismatch(%s): r0(t=%u d=%.4f g=%u) r1(t=%u d=%.4f g=%u) r2(t=%u) r3(t=%u) call(%.1f,%.1f,%.1f,%.1f) missv(%.1f,%.1f,%.1f,%.1f) magic=0x%x\n",
               tag ? tag : "?", h[0].type, h[0].distance, h[0].geometry_id, h[1].type, h[1].distance, h[1].geometry_id,
               h[2].type, h[3].type, h[0].callable_value, h[1].callable_value, h[2].callable_value, h[3].callable_value,
               h[0].miss_value, h[1].miss_value, h[2].miss_value, h[3].miss_value, h[0].meta_magic);
        return NO;
    }
    return YES;
}

static int run_selftest(void) {
    char err[1024];
    err[0] = 0;
    gResident = [NSMutableArray new];
    gAllocs = [NSMutableArray new];

    /* ================================================================== */
    /* 1. Standalone engine context                                        */
    /* ================================================================== */
    {
        MT8NRteContext solo = NULL;
        int rc = mt8nr_rtengine_context_create_standalone(&solo, err, sizeof(err));
        MT8NRteContextInfo si;
        memset(&si, 0, sizeof(si));
        if (rc == MT8NRE_OK && solo) rc = mt8nr_rtengine_context_query(solo, &si);
        expect(rc == MT8NRE_OK && solo && si.supports_raytracing == 1 && si.supports_metal4 == 1 && si.owns_rt_context == 1 &&
                   si.queue_is_attached == 0 && si.shared_residency_attached == 0 && si.timestamp_frequency_hz > 0 &&
                   si.device_name[0] != 0 && mt8nr_rtengine_context_rt(solo) != NULL,
               "standalone engine context create/query: device='%s' ray=%u metal4=%u owns_rt=%u queue_attached=%u shared_residency=%u ts_hz=%llu",
               si.device_name, si.supports_raytracing, si.supports_metal4, si.owns_rt_context, si.queue_is_attached,
               si.shared_residency_attached, (unsigned long long)si.timestamp_frequency_hz);
        mt8nr_rtengine_context_destroy(solo);
    }

    /* ================================================================== */
    /* 2. Shared-context attachment (emulates primary renderer)            */
    /* ================================================================== */
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTL4CommandQueue> queue = dev ? [dev newMTL4CommandQueue] : nil;
    NSError *rse = nil;
    id<MTLResidencySet> sharedRS = dev ? [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&rse] : nil;
    if (!dev || !queue || !sharedRS) {
        expect(NO, "Metal 4 device/queue/residency unavailable");
        return 1;
    }
    [queue addResidencySet:sharedRS];
    MT8NRteContextDesc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = (uint32_t)sizeof(cd);
    cd.flags = MT8NRE_CONTEXT_ATTACH_DEVICE | MT8NRE_CONTEXT_ATTACH_QUEUE | MT8NRE_CONTEXT_SHARED_RESIDENCY;
    cd.device = (__bridge void *)dev;
    cd.queue = (__bridge void *)queue;
    cd.residency_set = (__bridge void *)sharedRS;
    cd.label = "engine-selftest-shared";
    MT8NRteContext te = NULL;
    err[0] = 0;
    int rc = mt8nr_rtengine_context_create(&te, &cd, err, sizeof(err));
    if (!expect(rc == MT8NRE_OK && te != NULL, "engine context create attached to shared device/queue/residency (rc=%d%s%s)",
                rc, rc ? " err=" : "", rc ? err : ""))
        return 1;
    MT8NRteContextInfo ci;
    memset(&ci, 0, sizeof(ci));
    mt8nr_rtengine_context_query(te, &ci);
    MT8RTContext rt = mt8nr_rtengine_context_rt(te);
    expect(ci.owns_rt_context == 1 && ci.queue_is_attached == 1 && ci.shared_residency_attached == 1 &&
               ci.residency_is_attached == 0 && rt != NULL && mt8_rt_context_mtl_device(rt) != NULL,
           "shared engine context: owns_rt_context=%u queue_is_attached=%u shared_residency_attached=%u residency_is_attached=%u rt=%p",
           ci.owns_rt_context, ci.queue_is_attached, ci.shared_residency_attached, ci.residency_is_attached, rt);
    expect(strcmp(ci.label, "engine-selftest-shared") == 0 && ci.device_registry_id != 0 && ci.live_pipeline_tokens == 0 &&
               ci.live_accel_tokens == 0 && ci.retired_pending == 0,
           "shared engine context initial state clean (label='%s' live_pipelines=%u live_accels=%u retired_pending=%u)",
           ci.label, ci.live_pipeline_tokens, ci.live_accel_tokens, ci.retired_pending);

    /* ================================================================== */
    /* 3. MSL library + engine RT pipelines                                */
    /* ================================================================== */
    MT8RTLibrary rtlib = NULL;
    rc = mt8nr_rtengine_library_from_source(te, kEngineMSL, "engine-rt-selftest-msl", &rtlib, err, sizeof(err));
    if (!expect(rc == MT8NRE_OK && rtlib != NULL && mt8_rt_library_function_count(rtlib) >= 7,
                "engine MSL library compiled on B6 context (functions=%u%s%s)", rtlib ? mt8_rt_library_function_count(rtlib) : 0,
                rc ? " err=" : "", rc ? err : ""))
        return 1;

    /* Negative descriptor validation before creating the real pipeline. */
    {
        MT8NRtePipelineDesc bad;
        memset(&bad, 0, sizeof(bad));
        bad.struct_size = sizeof(bad);
        MT8NRtePipelineInfo bi;
        int r1 = mt8nr_rtengine_create_pipeline(te, 0x1001, &bad, &bi, err, sizeof(err));
        bad.kernel_name = "rt_plain_trace";
        bad.flags = MT8NRE_PIPELINE_FLAG_STATIC_LINKING | MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING;
        bad.rt_library = rtlib;
        int r2 = mt8nr_rtengine_create_pipeline(te, 0x1001, &bad, &bi, err, sizeof(err));
        bad.flags = 0;
        bad.layout.struct_size = (uint32_t)sizeof(MT8NRteBindingLayout);
        bad.layout.scene_buffer_index = 1; /* collides with default hit table index 1 */
        int r3 = mt8nr_rtengine_create_pipeline(te, 0x1001, &bad, &bi, err, sizeof(err));
        bad.layout.scene_buffer_index = 0;
        int r4 = mt8nr_rtengine_create_pipeline(te, 0, &bad, &bi, err, sizeof(err));
        expect(r1 == MT8NRE_ERR_INVALID && r2 == MT8NRE_ERR_INVALID && r3 == MT8NRE_ERR_INVALID && r4 == MT8NRE_ERR_INVALID,
               "pipeline descriptor validation rejects missing library/kernel (rc=%d), conflicting static+dynamic flags (rc=%d), layout slot collision (rc=%d), zero token (rc=%d)",
               r1, r2, r3, r4);
    }

    const char *ifn[2] = { "hit_pass", "hit_reject" };
    const char *cfn[4] = { "callable_double", "callable_offset", "miss_none", "miss_alt" };
    const char *pfn[1] = { "engine_private_helper" };
    MT8NRtePipelineDesc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = (uint32_t)sizeof(pd);
    pd.flags = MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING;
    pd.rt_library = rtlib;
    pd.kernel_name = "rt_engine_trace";
    pd.intersection_function_names = ifn;
    pd.intersection_function_count = 2;
    pd.callable_function_names = cfn;
    pd.callable_function_count = 4;
    pd.private_function_names = pfn;
    pd.private_function_count = 1;
    pd.max_call_stack_depth = 16;
    pd.max_recursion_depth = 1;
    pd.max_triangle_stack_depth = 16;
    pd.max_instance_stack_depth = 4;
    pd.payload_size = 16;
    pd.attribute_size = 8;
    pd.shader_group_count = 7;
    pd.shader_group_handle_size = 32;
    pd.shader_group_handle_alignment = 32;
    pd.shader_group_base_alignment = 64;
    pd.layout.struct_size = (uint32_t)sizeof(MT8NRteBindingLayout);
    pd.layout.scene_buffer_index = 0;
    pd.layout.hit_table_buffer_index = 1;
    pd.layout.callable_table_buffer_index = 2;
    pd.layout.miss_table_buffer_index = 3;
    pd.layout.sbt_metadata_buffer_index = 7;
    pd.engine_pipeline = 0xABCDEF01ull;
    pd.label = "engine-sbt-pipeline";
    MT8NRtePipelineInfo pinfo;
    memset(&pinfo, 0, sizeof(pinfo));
    rc = mt8nr_rtengine_create_pipeline(te, 0x1001, &pd, &pinfo, err, sizeof(err));
    if (!expect(rc == MT8NRE_OK, "create_pipeline token 0x1001 (dynamic linking, kernel rt_engine_trace, 2 intersection + 4 callable + 1 private) -> %s",
                rc ? err : "ok"))
        return 1;
    expect(pinfo.token == 0x1001 && pinfo.generation == 1 && pinfo.engine_pipeline == 0xABCDEF01ull && pinfo.live == 1 &&
               pinfo.dynamic_linking == 1 && pinfo.legacy_linking == 0 && pinfo.linked_kernel_count == 1 &&
               pinfo.linked_intersection_count == 2 && pinfo.linked_callable_count == 4 && pinfo.linked_private_count == 1 &&
               pinfo.max_call_stack_depth == 16 && pinfo.max_total_threads_per_threadgroup >= 64 && pinfo.thread_execution_width > 0 &&
               pinfo.payload_size == 16 && pinfo.attribute_size == 8 && pinfo.max_recursion_depth == 1 &&
               pinfo.shader_group_count == 7 && pinfo.shader_group_handle_size == 32 && pinfo.shader_group_handle_alignment == 32 &&
               pinfo.shader_group_base_alignment == 64 && strcmp(pinfo.kernel_name, "rt_engine_trace") == 0 &&
               pinfo.layout.hit_table_buffer_index == 1 && pinfo.layout.sbt_metadata_buffer_index == 7,
           "pipeline info: gen=%llu dyn=%u legacy=%u linked(k=%u i=%u c=%u p=%u) maxThreads=%u maxCallStack=%u groups=%u kernel='%s' layout(meta=%u)",
           (unsigned long long)pinfo.generation, pinfo.dynamic_linking, pinfo.legacy_linking, pinfo.linked_kernel_count,
           pinfo.linked_intersection_count, pinfo.linked_callable_count, pinfo.linked_private_count,
           pinfo.max_total_threads_per_threadgroup, pinfo.max_call_stack_depth, pinfo.shader_group_count, pinfo.kernel_name,
           pinfo.layout.sbt_metadata_buffer_index);
    {
        int rdup = mt8nr_rtengine_create_pipeline(te, 0x1001, &pd, NULL, err, sizeof(err));
        expect(rdup == MT8NRE_ERR_EXISTS, "duplicate live pipeline token rejected (rc=%d)", rdup);
    }
    {
        MT8NRtePipelineInfo li;
        int lcnt = mt8nr_rtengine_pipeline_linked_function_count(te, 0x1001);
        char n0[64]; uint32_t k0 = 0;
        int lrc = mt8nr_rtengine_pipeline_linked_function_info(te, 0x1001, 0, n0, sizeof(n0), &k0);
        expect(lcnt == 8 && lrc == MT8NRE_OK && strcmp(n0, "rt_engine_trace") == 0 && k0 == MT8_RT_FN_KIND_KERNEL &&
                   mt8nr_rtengine_pipeline_info(te, 0x1001, &li) == MT8NRE_OK && li.live_sbt_tables == 0,
               "pipeline linked function enumeration: count=%d [0]='%s' kind=%u", lcnt, n0, k0);
    }

    /* Shader-group handles. */
    MT8RTFunctionHandle hPass = NULL, hReject = NULL, hDouble = NULL, hOffset = NULL, hMissNone = NULL, hMissAlt = NULL;
    {
        int r1 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "hit_pass", &hPass, err, sizeof(err));
        int r2 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "hit_reject", &hReject, err, sizeof(err));
        int r3 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "callable_double", &hDouble, err, sizeof(err));
        int r4 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "callable_offset", &hOffset, err, sizeof(err));
        int r5 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "miss_none", &hMissNone, err, sizeof(err));
        int r6 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "miss_alt", &hMissAlt, err, sizeof(err));
        MT8RTFunctionHandle missing = NULL;
        int r7 = mt8nr_rtengine_pipeline_function_handle(te, 0x1001, "no_such_function", &missing, err, sizeof(err));
        char hn[64]; hn[0] = 0;
        if (hOffset) mt8_rt_function_handle_name(hOffset, hn, sizeof(hn));
        expect(r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 && r5 == 0 && r6 == 0 && r7 == MT8NRE_ERR_NOT_FOUND && missing == NULL &&
                   mt8_rt_function_handle_kind(hPass) == MT8_RT_HANDLE_KIND_INTERSECTION &&
                   mt8_rt_function_handle_kind(hReject) == MT8_RT_HANDLE_KIND_INTERSECTION &&
                   mt8_rt_function_handle_kind(hDouble) == MT8_RT_HANDLE_KIND_VISIBLE &&
                   mt8_rt_function_handle_kind(hOffset) == MT8_RT_HANDLE_KIND_VISIBLE &&
                   mt8_rt_function_handle_kind(hMissNone) == MT8_RT_HANDLE_KIND_VISIBLE &&
                   mt8_rt_function_handle_kind(hMissAlt) == MT8_RT_HANDLE_KIND_VISIBLE && strcmp(hn, "callable_offset") == 0,
               "shader-group handle queries: hit_pass/hit_reject=intersection, callable_double/callable_offset/miss_none/miss_alt=visible ('%s'), unknown rejected rc=%d",
               hn, r7);
    }

    /* Token 0x1005: legacy linkedFunctions fallback via engine descriptor. */
    {
        MT8NRtePipelineDesc ld = pd;
        ld.flags = MT8NRE_PIPELINE_FLAG_LEGACY_LINKING;
        ld.label = "engine-legacy-pipeline";
        ld.engine_pipeline = 0x5555;
        ld.private_function_count = 0;
        ld.private_function_names = NULL;
        MT8NRtePipelineInfo li;
        memset(&li, 0, sizeof(li));
        int r = mt8nr_rtengine_create_pipeline(te, 0x1005, &ld, &li, err, sizeof(err));
        expect(r == MT8NRE_OK && li.legacy_linking == 1 && li.dynamic_linking == 0 && li.linked_intersection_count == 2 &&
                   li.linked_callable_count == 4 && li.generation > 1,
               "legacy linkedFunctions fallback pipeline token 0x1005 (legacy=%u dynamic=%u linked i=%u c=%u gen=%llu)",
               li.legacy_linking, li.dynamic_linking, li.linked_intersection_count, li.linked_callable_count,
               (unsigned long long)li.generation);
        if (r == MT8NRE_OK) {
            int ur = mt8nr_rtengine_unregister_pipeline(te, 0x1005, err, sizeof(err));
            int ur2 = mt8nr_rtengine_unregister_pipeline(te, 0x1005, err, sizeof(err));
            expect(ur == MT8NRE_OK && ur2 == MT8NRE_ERR_NOT_FOUND, "unregister pipeline 0x1005 (rc=%d), repeat unregister rejected rc=%d", ur, ur2);
        }
    }

    /* Token 0x1003: create_pipeline with bridged id<MTLLibrary> (wrapped/owned) - tiny non-RT library. */
    {
        NSError *le = nil;
        id<MTLLibrary> mtlLib = [dev newLibraryWithSource:@(kNoopMTLMSL) options:nil error:&le];
        if (!expect(mtlLib != nil, "tiny MTLLibrary compiled for mtl_library pipeline path")) return 1;
        MT8NRtePipelineDesc nd;
        memset(&nd, 0, sizeof(nd));
        nd.struct_size = sizeof(nd);
        nd.mtl_library = (__bridge void *)mtlLib;
        nd.kernel_name = "noop_kernel";
        nd.label = "engine-mtllib-pipeline";
        MT8NRtePipelineInfo ni;
        int nr = mt8nr_rtengine_create_pipeline(te, 0x1003, &nd, &ni, err, sizeof(err));
        int nrc = ni.live ? mt8nr_rtengine_unregister_pipeline(te, 0x1003, err, sizeof(err)) : -999;
        expect(nr == MT8NRE_OK && nrc == MT8NRE_OK && ni.generation > 0 && ni.legacy_linking == 0 && ni.dynamic_linking == 0 &&
                   strcmp(ni.kernel_name, "noop_kernel") == 0 && (ni.flags & MT8NRE_PIPELINE_FLAG_STATIC_LINKING) != 0,
               "create_pipeline token 0x1003 from bridged id<MTLLibrary> (wrapped+owned lib, kernel='%s' flags=0x%x gen=%llu) and unregister",
               ni.kernel_name, ni.flags, (unsigned long long)ni.generation);
    }

    /* Token 0x1004: spin kernel pipeline used to hold a GPU commit in flight. */
    {
        MT8NRtePipelineDesc sp;
        memset(&sp, 0, sizeof(sp));
        sp.struct_size = sizeof(sp);
        sp.rt_library = rtlib;
        sp.kernel_name = "spin_kernel";
        sp.label = "engine-spin-pipeline";
        MT8NRtePipelineInfo si;
        int sr = mt8nr_rtengine_create_pipeline(te, 0x1004, &sp, &si, err, sizeof(err));
        expect(sr == MT8NRE_OK && si.generation > 0 && strcmp(si.kernel_name, "spin_kernel") == 0 &&
                   (si.flags & MT8NRE_PIPELINE_FLAG_STATIC_LINKING) != 0,
               "create_pipeline token 0x1004 spin_kernel (static linking, gen=%llu)", (unsigned long long)si.generation);
        if (sr != MT8NRE_OK) return 1;
    }

    /* Token 0x1002: register_pipeline (external MT8RTPipeline) + generation test. */
    MT8NRtePipelineDesc plainDesc;
    memset(&plainDesc, 0, sizeof(plainDesc));
    plainDesc.struct_size = (uint32_t)sizeof(plainDesc);
    plainDesc.rt_library = rtlib;
    plainDesc.kernel_name = "rt_plain_trace";
    plainDesc.label = "plain-external";
    MT8RTPipeline make_plain = NULL;
    {
        MT8RTPipelineDesc rtd;
        memset(&rtd, 0, sizeof(rtd));
        rtd.struct_size = (uint32_t)sizeof(rtd);
        rtd.library = rtlib;
        rtd.kernel_name = "rt_plain_trace";
        rtd.label = "plain-pipe-gen1";
        int prc = mt8_rt_pipeline_create(rt, &rtd, &make_plain, err, sizeof(err));
        if (!expect(prc == MT8_RT_OK && make_plain != NULL, "B6 core MT8RTPipeline created for register_pipeline path%s%s",
                    prc ? " err=" : "", prc ? err : ""))
            return 1;
    }
    uint64_t genPlain2 = 0;
    {
        MT8NRtePipelineInfo t1;
        memset(&t1, 0, sizeof(t1));
        int krc = mt8nr_rtengine_register_pipeline(te, 0x1002, make_plain, NULL, "plain-registered", &t1, err, sizeof(err));
        expect(krc == MT8NRE_OK && t1.token == 0x1002 && t1.generation > 0 && t1.linked_kernel_count == 1 &&
                   strcmp(t1.kernel_name, "rt_plain_trace") == 0 && strcmp(t1.label, "plain-registered") == 0 &&
                   t1.layout.scene_buffer_index == 0 && t1.layout.hit_table_buffer_index == 1 &&
                   t1.layout.callable_table_buffer_index == 2 && t1.layout.miss_table_buffer_index == 3 &&
                   t1.layout.sbt_metadata_buffer_index == 0 && (t1.flags & MT8NRE_PIPELINE_FLAG_STATIC_LINKING) != 0,
               "register_pipeline token 0x1002 (external handle) gen=%llu kernel='%s' layout defaults hit=%u callable=%u miss=%u meta=%u",
               (unsigned long long)t1.generation, t1.kernel_name, t1.layout.hit_table_buffer_index,
               t1.layout.callable_table_buffer_index, t1.layout.miss_table_buffer_index, t1.layout.sbt_metadata_buffer_index);
        int urc = mt8nr_rtengine_unregister_pipeline(te, 0x1002, err, sizeof(err));
        expect(urc == MT8NRE_OK, "unregister pipeline 0x1002 first registration (native pipeline destroyed) rc=%d", urc);
        /* Re-create + re-register the same token: context-monotonic generation must advance. */
        MT8RTPipelineDesc rtd;
        memset(&rtd, 0, sizeof(rtd));
        rtd.struct_size = (uint32_t)sizeof(rtd);
        rtd.library = rtlib;
        rtd.kernel_name = "rt_plain_trace";
        rtd.label = "plain-pipe-second";
        MT8RTPipeline pipe2 = NULL;
        int prc = mt8_rt_pipeline_create(rt, &rtd, &pipe2, err, sizeof(err));
        MT8NRtePipelineInfo t2;
        memset(&t2, 0, sizeof(t2));
        int krc2 = prc == MT8_RT_OK ? mt8nr_rtengine_register_pipeline(te, 0x1002, pipe2, NULL, "plain-registered", &t2, err, sizeof(err)) : prc;
        expect(krc2 == MT8NRE_OK && t2.generation > t1.generation, "re-register pipeline token 0x1002 advances generation %llu -> %llu",
               (unsigned long long)t1.generation, (unsigned long long)t2.generation);
        if (krc2 != MT8NRE_OK) return 1;
        genPlain2 = t2.generation;
    }
    {
        /* wrong-kind pipeline handle for register_pipeline */
        int brc = mt8nr_rtengine_register_pipeline(te, 0x1999, (MT8RTPipeline)te, NULL, "bad", NULL, err, sizeof(err));
        expect(brc == MT8NRE_ERR_STATE, "register_pipeline rejects non-MT8RTPipeline handle (rc=%d)", brc);
    }

    /* ================================================================== */
    /* 4. Geometry, scratch, BLAS/TLAS creation + accel token registry     */
    /* ================================================================== */
    V3 verts[6] = {
        {-1, -1, 0}, {1, -1, 0}, {0, 1, 0},   /* geom 0: near triangle at z=0 */
        {4, -1, 3}, {6, -1, 3}, {5, 1, 3},    /* geom 1: far triangle at z=3, x in [4,6] */
    };
    uint32_t indices[6] = { 0, 1, 2, 3, 4, 5 };
    id<MTLBuffer> vb = resident_buf(rt, dev, verts, sizeof(verts), "engine-verts", err, sizeof(err));
    id<MTLBuffer> ib = resident_buf(rt, dev, indices, sizeof(indices), "engine-indices", err, sizeof(err));
    if (!vb || !ib) { expect(NO, "geometry buffers failed: %s", err); return 1; }

    MT8RTTriangleGeometryDesc triGeoms[2];
    memset(triGeoms, 0, sizeof(triGeoms));
    triGeoms[0].struct_size = (uint32_t)sizeof(MT8RTTriangleGeometryDesc);
    triGeoms[0].flags = MT8_RT_GEOM_FLAG_NONE; /* non-opaque: invokes intersection function */
    triGeoms[0].intersection_function_table_offset = 0;
    triGeoms[0].vertex_format = MT8_RT_VERTEX_FLOAT3;
    triGeoms[0].vertex_stride = sizeof(V3);
    triGeoms[0].index_type = MT8_RT_INDEX_UINT32;
    triGeoms[0].triangle_count = 1;
    triGeoms[0].vertex_buffer_address = vb.gpuAddress;
    triGeoms[0].vertex_buffer_length = vb.length;
    triGeoms[0].index_buffer_address = ib.gpuAddress;
    triGeoms[0].index_buffer_length = ib.length;
    triGeoms[0].label = "near-tri";
    triGeoms[1] = triGeoms[0];
    triGeoms[1].intersection_function_table_offset = 1;
    triGeoms[1].index_buffer_address = ib.gpuAddress + 3 * sizeof(uint32_t);
    triGeoms[1].index_buffer_length = 12;
    triGeoms[1].label = "far-tri";
    MT8RTBLASDesc blasTriDesc;
    memset(&blasTriDesc, 0, sizeof(blasTriDesc));
    blasTriDesc.struct_size = (uint32_t)sizeof(blasTriDesc);
    blasTriDesc.geometry_count = 2;
    blasTriDesc.triangles = triGeoms;
    blasTriDesc.label = "blas-engine-nonopaque";

    MT8RTTriangleGeometryDesc opaqueGeom;
    memset(&opaqueGeom, 0, sizeof(opaqueGeom));
    opaqueGeom.struct_size = (uint32_t)sizeof(opaqueGeom);
    opaqueGeom.flags = MT8_RT_GEOM_FLAG_OPAQUE;
    opaqueGeom.vertex_format = MT8_RT_VERTEX_FLOAT3;
    opaqueGeom.vertex_stride = sizeof(V3);
    opaqueGeom.index_type = MT8_RT_INDEX_UINT32;
    opaqueGeom.triangle_count = 1;
    opaqueGeom.vertex_buffer_address = vb.gpuAddress;
    opaqueGeom.vertex_buffer_length = vb.length;
    opaqueGeom.index_buffer_address = ib.gpuAddress;
    opaqueGeom.index_buffer_length = ib.length;
    opaqueGeom.label = "opaque-near-tri";
    MT8RTBLASDesc blasOpaqueDesc;
    memset(&blasOpaqueDesc, 0, sizeof(blasOpaqueDesc));
    blasOpaqueDesc.struct_size = (uint32_t)sizeof(blasOpaqueDesc);
    blasOpaqueDesc.geometry_count = 1;
    blasOpaqueDesc.triangles = &opaqueGeom;
    blasOpaqueDesc.label = "blas-engine-opaque";

    MT8RTAccel blasTri = NULL, blasOpaque = NULL, tlasMain = NULL, tlasAlt = NULL, tlasMain2 = NULL, tlasOpaque = NULL;
    rc = mt8_rt_blas_create(rt, &blasTriDesc, 0, &blasTri, err, sizeof(err));
    int rc2 = mt8_rt_blas_create(rt, &blasOpaqueDesc, 0, &blasOpaque, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && rc2 == MT8_RT_OK && blasTri && blasOpaque, "B6 BLAS creation (non-opaque 2-geom + opaque 1-geom)%s",
                (rc || rc2) ? err : ""))
        return 1;

    /* Register BLAS tokens first (info needed for instance descriptor resource IDs). */
    int reg1 = mt8nr_rtengine_register_accel(te, 0x2001, blasTri, 0, err, sizeof(err));
    int reg2 = mt8nr_rtengine_register_accel(te, 0x2003, blasOpaque, 0, err, sizeof(err));
    MT8NRteAccelInfo aiTri, aiOpaque;
    memset(&aiTri, 0, sizeof(aiTri));
    memset(&aiOpaque, 0, sizeof(aiOpaque));
    if (reg1 == MT8NRE_OK) mt8nr_rtengine_accel_info(te, 0x2001, &aiTri);
    if (reg2 == MT8NRE_OK) mt8nr_rtengine_accel_info(te, 0x2003, &aiOpaque);
    expect(reg1 == MT8NRE_OK && reg2 == MT8NRE_OK && aiTri.kind == MT8NRE_ACCEL_KIND_BLAS && aiTri.generation > 0 &&
               aiTri.gpu_resource_id != 0 && aiTri.size_bytes > 0 && aiTri.build_scratch_bytes > 0 &&
               aiOpaque.kind == MT8NRE_ACCEL_KIND_BLAS && aiOpaque.generation > aiTri.generation && aiOpaque.gpu_resource_id != 0,
           "register BLAS tokens: 0x2001 gen=%llu res_id=%llu size=%llu scratch=%llu; 0x2003 gen=%llu res_id=%llu size=%llu",
           (unsigned long long)aiTri.generation, (unsigned long long)aiTri.gpu_resource_id, (unsigned long long)aiTri.size_bytes,
           (unsigned long long)aiTri.build_scratch_bytes, (unsigned long long)aiOpaque.generation,
           (unsigned long long)aiOpaque.gpu_resource_id, (unsigned long long)aiOpaque.size_bytes);
    {
        int drc = mt8nr_rtengine_register_accel(te, 0x2001, blasTri, 0, err, sizeof(err));
        /* NOTE: duplicate registration must not consume the handle; the live record keeps ownership. */
        expect(drc == MT8NRE_ERR_EXISTS, "duplicate live accel token 0x2001 rejected without consuming handle (rc=%d)", drc);
        int badptr = mt8nr_rtengine_register_accel(te, 0x2099, (MT8RTAccel)(uintptr_t)0x12345678u, 0, err, sizeof(err));
        int wrongkind = mt8nr_rtengine_register_accel(te, 0x2098, (MT8RTAccel)make_plain, 0, err, sizeof(err));
        int zero = mt8nr_rtengine_register_accel(te, 0, blasTri, 0, err, sizeof(err));
        expect(badptr == MT8NRE_ERR_STATE && wrongkind == MT8NRE_ERR_STATE && zero == MT8NRE_ERR_INVALID,
               "register_accel validation: bogus handle rc=%d, wrong-kind handle rc=%d, zero token rc=%d", badptr, wrongkind, zero);
    }

    /* Instance buffers. */
    id<MTLBuffer> instTriBuf = resident_buf(rt, dev, NULL, 256, "inst-tri", err, sizeof(err));
    id<MTLBuffer> instOpaqueBuf = resident_buf(rt, dev, NULL, 256, "inst-opaque", err, sizeof(err));
    if (!instTriBuf || !instOpaqueBuf) { expect(NO, "instance buffers failed: %s", err); return 1; }
    {
        MT8RTInstanceIndirect inst;
        MT8RTInstanceIndirectDesc id;
        memset(&id, 0, sizeof(id));
        id.struct_size = (uint32_t)sizeof(id);
        id.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING;
        id.mask = 0xFF;
        id.user_id = 77;
        id.intersection_function_table_offset = 0;
        id.acceleration_structure_id = aiTri.gpu_resource_id;
        mt8_rt_instance_indirect_init(&inst, &id);
        memcpy(instTriBuf.contents, &inst, sizeof(inst));
        memset(&id, 0, sizeof(id));
        id.struct_size = (uint32_t)sizeof(id);
        id.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING | MT8_RT_INSTANCE_OPTION_OPAQUE;
        id.mask = 0xFF;
        id.user_id = 33;
        id.acceleration_structure_id = aiOpaque.gpu_resource_id;
        mt8_rt_instance_indirect_init(&inst, &id);
        memcpy(instOpaqueBuf.contents, &inst, sizeof(inst));
    }
    MT8RTLASDesc make_las_desc = {0};
    make_las_desc.struct_size = (uint32_t)sizeof(MT8RTLASDesc);
    make_las_desc.instance_descriptor_type = MT8_RT_INSTANCE_INDIRECT;
    make_las_desc.instance_count = 1;
    make_las_desc.instance_descriptor_address = instTriBuf.gpuAddress;
    make_las_desc.instance_descriptor_length = instTriBuf.length;
    make_las_desc.instance_descriptor_stride = mt8_rt_instance_indirect_stride();
    make_las_desc.matrix_layout = MT8_RT_MATRIX_COLUMN_MAJOR;
    make_las_desc.label = "tlas-engine-tri";
    MT8RTLASDesc tlasOpaqueDesc = make_las_desc;
    tlasOpaqueDesc.instance_descriptor_address = instOpaqueBuf.gpuAddress;
    tlasOpaqueDesc.instance_descriptor_length = instOpaqueBuf.length;
    tlasOpaqueDesc.label = "tlas-engine-opaque";
    rc = mt8_rt_tlas_create(rt, &make_las_desc, 0, &tlasMain, err, sizeof(err));
    rc2 = mt8_rt_tlas_create(rt, &make_las_desc, 0, &tlasAlt, err, sizeof(err));
    int rc3 = mt8_rt_tlas_create(rt, &make_las_desc, 0, &tlasMain2, err, sizeof(err));
    int rc4 = mt8_rt_tlas_create(rt, &tlasOpaqueDesc, 0, &tlasOpaque, err, sizeof(err));
    if (!expect(rc == 0 && rc2 == 0 && rc3 == 0 && rc4 == 0 && tlasMain && tlasAlt && tlasMain2 && tlasOpaque,
                "B6 TLAS creation x4 (tri main/alt/main2 + opaque)%s", (rc || rc2 || rc3 || rc4) ? err : ""))
        return 1;

    MT8RTBuildSizes sTri = {0,0,0}, sOpaque = {0,0,0}, sTlas = {0,0,0};
    mt8_rt_blas_sizes(rt, &blasTriDesc, &sTri, err, sizeof(err));
    mt8_rt_blas_sizes(rt, &blasOpaqueDesc, &sOpaque, err, sizeof(err));
    mt8_rt_tlas_sizes(rt, &make_las_desc, &sTlas, err, sizeof(err));
    uint64_t scratchNeed = sTri.build_scratch_size;
    if (sOpaque.build_scratch_size > scratchNeed) scratchNeed = sOpaque.build_scratch_size;
    if (sTlas.build_scratch_size > scratchNeed) scratchNeed = sTlas.build_scratch_size;
    if (scratchNeed < 4096) scratchNeed = 4096;
    scratchNeed = (scratchNeed + 255) & ~255ull;
    id<MTLBuffer> scratch = resident_buf(rt, dev, NULL, (NSUInteger)scratchNeed, "engine-scratch", err, sizeof(err));
    if (!scratch) { expect(NO, "scratch buffer failed: %s", err); return 1; }

    /* Build everything in one B6 command. */
    {
        id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
        MT8RTCommand rcmd = NULL;
        int brc = mt8_rt_command_begin(rt, (__bridge void *)cb, "engine-build", &rcmd, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_build(rcmd, blasTri, scratch.gpuAddress, scratch.length, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_build(rcmd, blasOpaque, scratch.gpuAddress, scratch.length, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_build(rcmd, tlasMain, scratch.gpuAddress, scratch.length, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_build(rcmd, tlasAlt, scratch.gpuAddress, scratch.length, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_build(rcmd, tlasMain2, scratch.gpuAddress, scratch.length, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_build(rcmd, tlasOpaque, scratch.gpuAddress, scratch.length, err, sizeof(err));
        if (brc == MT8_RT_OK) brc = mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE);
        int erc = rcmd ? mt8_rt_command_end(rcmd, err, sizeof(err)) : brc;
        if (erc != MT8_RT_OK) brc = erc;
        [cb endCommandBuffer];
        MT8RTFence fence = NULL;
        mt8_rt_fence_create(rt, &fence, err, sizeof(err));
        double gs = 0, ge = 0; int fb = 0; uint64_t ser = 0;
        int src = brc == MT8_RT_OK ? te_submit_wait(te, queue, cb, fence, "engine-build-as", &gs, &ge, &ser, &fb, err, sizeof(err)) : brc;
        expect(src == MT8NRE_OK && fb == 1 && ser >= 1 && ge >= gs && mt8_rt_fence_signaled_value(fence) >= 1,
               "B6 acceleration structures built (2 BLAS + 4 TLAS) with MTL4CommitFeedback: serial=%llu GPU %.4f -> %.4f ms, fence signaled",
               (unsigned long long)ser, (gs > 0 ? (gs - floor(gs)) * 0.0 : 0.0) + (ge - gs) * 1000.0, (ge - gs) * 1000.0);
        if (fence) mt8_rt_fence_destroy(fence);
        if (src != MT8NRE_OK) { printf("[MT8-NATIVE-RT-ENGINE] INFO build failure rc=%d err=%s\n", src, err); return 1; }
        /* commit feedback for an unknown serial must report NOT_FOUND, and note_commit serial has no feedback record */
        double a = 0, b = 0;
        int fbad = mt8nr_rtengine_commit_feedback(te, ser + 100000, &a, &b, err, sizeof(err));
        expect(fbad == MT8NRE_ERR_NOT_FOUND, "commit_feedback rejects unknown serial rc=%d", fbad);
    }
    /* Register TLAS tokens. */
    uint64_t genTlasMain = 0, genTlasOpaque = 0;
    {
        int r1 = mt8nr_rtengine_register_accel(te, 0x2002, tlasMain, 0, err, sizeof(err));
        int r2 = mt8nr_rtengine_register_accel(te, 0x2004, tlasOpaque, 0, err, sizeof(err));
        MT8NRteAccelInfo tiMain, tiOpaque;
        memset(&tiMain, 0, sizeof(tiMain));
        memset(&tiOpaque, 0, sizeof(tiOpaque));
        int ir = r1 == 0 ? mt8nr_rtengine_accel_info(te, 0x2002, &tiMain) : r1;
        int ir2 = r2 == 0 ? mt8nr_rtengine_accel_info(te, 0x2004, &tiOpaque) : r2;
        genTlasMain = tiMain.generation;
        genTlasOpaque = tiOpaque.generation;
        expect(r1 == MT8NRE_OK && r2 == MT8NRE_OK && ir == MT8NRE_OK && ir2 == MT8NRE_OK &&
                   tiMain.kind == MT8NRE_ACCEL_KIND_TLAS && tiMain.generation > aiOpaque.generation &&
                   tiMain.gpu_resource_id != 0 && tiMain.size_bytes > 0 && tiMain.build_scratch_bytes > 0 &&
                   tiOpaque.kind == MT8NRE_ACCEL_KIND_TLAS && tiOpaque.generation > tiMain.generation && tiOpaque.gpu_resource_id != 0,
               "register TLAS tokens 0x2002 (gen=%llu res_id=%llu size=%llu) and 0x2004 (gen=%llu res_id=%llu); context-monotonic generations",
               (unsigned long long)tiMain.generation, (unsigned long long)tiMain.gpu_resource_id, (unsigned long long)tiMain.size_bytes,
               (unsigned long long)tiOpaque.generation, (unsigned long long)tiOpaque.gpu_resource_id);
        int rbad = mt8nr_rtengine_register_accel(te, 0x2005, tlasAlt, 0x80u, err, sizeof(err));
        expect(rbad == MT8NRE_ERR_INVALID, "register_accel rejects unknown flags (rc=%d)", rbad);
        tlasMain = NULL;      /* handle now owned by token 0x2002 */
        tlasOpaque = NULL;    /* handle now owned by token 0x2004 */
    }

    /* ================================================================== */
    /* 5. SBT tables, function handles, region validation                  */
    /* ================================================================== */
    id<MTLBuffer> sbtBuf = resident_buf(rt, dev, NULL, 0x4000, "engine-sbt-device-spans", err, sizeof(err));
    if (!sbtBuf) { expect(NO, "sbt span buffer failed: %s", err); return 1; }
    uint64_t sbtBase = sbtBuf.gpuAddress;
    const uint64_t kSbtStride = 64;
    uint64_t rayBase = sbtBase + 0x0000, missBase = sbtBase + 0x1000, hitBase = sbtBase + 0x2000, callBase = sbtBase + 0x3000;

    MT8NRteSbtTable tableA = NULL, tableB = NULL, tableC = NULL;
    MT8NRteSbtTableDesc sda;
    memset(&sda, 0, sizeof(sda));
    sda.struct_size = (uint32_t)sizeof(sda);
    sda.pipeline_token = 0x1001;
    sda.raygen_count = 2;
    sda.miss_count = 4;
    sda.hit_count = 4;
    sda.callable_count = 4;
    sda.label = "sbt-A-default";
    rc = mt8nr_rtengine_sbt_table_create(te, &sda, &tableA, err, sizeof(err));
    if (!expect(rc == MT8NRE_OK && tableA != NULL, "SBT table A created (raygen=2 miss=4 hit=4 callable=4, default for token 0x1001): %s",
                rc ? err : "ok"))
        return 1;
    {
        MT8NRteSbtTableInfo tia;
        memset(&tia, 0, sizeof(tia));
        int irc = mt8nr_rtengine_sbt_table_info(tableA, &tia);
        MT8NRteSbtTable def = mt8nr_rtengine_sbt_default_table(te, 0x1001);
        expect(irc == MT8NRE_OK && tia.pipeline_token == 0x1001 && tia.pipeline_generation == 1 && tia.sbt_generation == 1 &&
                   tia.raygen_count == 2 && tia.miss_count == 4 && tia.hit_count == 4 && tia.callable_count == 4 &&
                   tia.hit_table_function_count == 4 && tia.default_hit_signature == MT8NRE_SBT_IF_SIGNATURE_DEFAULT &&
                   tia.hit_signatures_set == 0 && tia.metadata_buffer_gpu_address != 0 && tia.live == 1 &&
                   tia.layout.sbt_metadata_buffer_index == 7 && mt8nr_rtengine_sbt_table_hit_table(tableA) != NULL &&
                   mt8nr_rtengine_sbt_table_callable_table(tableA) != NULL && mt8nr_rtengine_sbt_table_miss_table(tableA) != NULL &&
                   mt8nr_rtengine_sbt_table_metadata_buffer(tableA) != NULL && def == tableA,
               "SBT table A info: gen(p=%llu sbt=%llu) counts r=%u m=%u h=%u c=%u ift=%u meta_gpu=0x%llx default_table=%s",
               (unsigned long long)tia.pipeline_generation, (unsigned long long)tia.sbt_generation, tia.raygen_count,
               tia.miss_count, tia.hit_count, tia.callable_count, tia.hit_table_function_count,
               (unsigned long long)tia.metadata_buffer_gpu_address, def == tableA ? "tableA" : "other");
    }
    /* Table B: explicit, non-default, populated with pass/pass hit functions. */
    {
        MT8NRteSbtTableDesc sdb;
        memset(&sdb, 0, sizeof(sdb));
        sdb.struct_size = (uint32_t)sizeof(sdb);
        sdb.flags = MT8NRE_SBT_FLAG_NO_DEFAULT;
        sdb.pipeline_token = 0x1001;
        sdb.expected_pipeline_generation = 1;
        sdb.raygen_count = 0; /* default 1 */
        sdb.miss_count = 2;
        sdb.hit_count = 4;
        sdb.callable_count = 2;
        sdb.label = "sbt-B-explicit";
        int brc = mt8nr_rtengine_sbt_table_create(te, &sdb, &tableB, err, sizeof(err));
        MT8NRteSbtTableDesc sdb2 = sdb;
        expect(brc == MT8NRE_OK && tableB != NULL && mt8nr_rtengine_sbt_default_table(te, 0x1001) == tableA,
               "SBT table B created with NO_DEFAULT (default table remains A) rc=%d", brc);
        /* table C on plain pipeline 0x1002 (layout metadata index 0) for metadata-flag negative test. */
        MT8NRteSbtTableDesc sdc;
        memset(&sdc, 0, sizeof(sdc));
        sdc.struct_size = (uint32_t)sizeof(sdc);
        sdc.flags = MT8NRE_SBT_FLAG_NO_DEFAULT;
        sdc.pipeline_token = 0x1002;
        sdc.expected_pipeline_generation = genPlain2;
        sdc.raygen_count = 1;
        sdc.label = "sbt-C-no-metadata-slot";
        int crc = mt8nr_rtengine_sbt_table_create(te, &sdc, &tableC, err, sizeof(err));
        expect(crc == MT8NRE_OK && tableC != NULL, "SBT table C created for plain pipeline token 0x1002 (layout metadata index 0) rc=%d", crc);
        /* Table creation negative validation. */
        MT8NRteSbtTable bad = NULL;
        MT8NRteSbtTableDesc bd = sdb2;
        bd.pipeline_token = 0x7777;
        int n1 = mt8nr_rtengine_sbt_table_create(te, &bd, &bad, err, sizeof(err));
        bd = sdb2;
        bd.expected_pipeline_generation = 99;
        int n2 = mt8nr_rtengine_sbt_table_create(te, &bd, &bad, err, sizeof(err));
        bd = sdb2;
        bd.hit_count = MT8NRE_SBT_MAX_HIT_RECORDS + 1;
        int n3 = mt8nr_rtengine_sbt_table_create(te, &bd, &bad, err, sizeof(err));
        bd = sdb2;
        bd.hit_table_function_count = 2; /* < hit_count 4 */
        int n4 = mt8nr_rtengine_sbt_table_create(te, &bd, &bad, err, sizeof(err));
        expect(n1 == MT8NRE_ERR_NOT_FOUND && n2 == MT8NRE_ERR_STALE && n3 == MT8NRE_ERR_LIMIT && n4 == MT8NRE_ERR_INVALID && bad == NULL,
               "SBT table create validation: unknown pipeline rc=%d, expected generation mismatch rc=%d, hit_count over max rc=%d, IFT count < hit_count rc=%d",
               n1, n2, n3, n4);
    }
    /* Populate records. */
    {
        char e[512];
        int r1 = mt8nr_rtengine_sbt_set_raygen_record(tableA, 0, 0xFEEDFACEull, NULL, NULL, NULL, err, sizeof(err));
        int r2 = mt8nr_rtengine_sbt_set_raygen_record(tableA, 2, 0, NULL, NULL, NULL, err, sizeof(err)); /* out of range */
        int r3 = mt8nr_rtengine_sbt_set_hit_function(tableA, 0, hReject, 0x1111);
        int r4 = mt8nr_rtengine_sbt_set_hit_function(tableA, 1, hPass, 0x2222);
        int r5 = mt8nr_rtengine_sbt_set_hit_signature(tableA, 2, MT8NRE_SBT_IF_SIGNATURE_DEFAULT, 0x3333);
        int r6 = mt8nr_rtengine_sbt_set_hit_signature(tableA, 3, MT8NRE_SBT_IF_SIGNATURE_DEFAULT, 0x4444);
        int r7 = mt8nr_rtengine_sbt_set_miss_function(tableA, 0, hMissNone, 0xA0);
        int r8 = mt8nr_rtengine_sbt_set_miss_function(tableA, 1, hMissAlt, 0xA1);
        int r9 = mt8nr_rtengine_sbt_set_callable_function(tableA, 0, hDouble, 0xC0);
        int r10 = mt8nr_rtengine_sbt_set_callable_function(tableA, 1, hOffset, 0xC1);
        MT8NRteSbtTableInfo tia;
        mt8nr_rtengine_sbt_table_info(tableA, &tia);
        expect(r1 == 0 && r2 == MT8NRE_ERR_LIMIT && r3 == 0 && r4 == 0 && r5 == 0 && r6 == 0 && r7 == 0 && r8 == 0 && r9 == 0 && r10 == 0 &&
                   tia.raygen_records_explicit == 1 && tia.hit_functions_set == 2 && tia.hit_signatures_set == 2 &&
                   tia.miss_functions_set == 2 && tia.callable_functions_set == 2 && tia.sbt_generation > 1,
               "table A records populated: hit[0]=reject [1]=pass [2,3]=opaque signatures, miss[0,1], callable[0,1], raygen[0] user 0xFEEDFACE (sbt_generation=%llu, out-of-range rc=%d)",
               (unsigned long long)tia.sbt_generation, r2);
        (void)e;
        /* Wrong-kind handle rejections and out-of-range records. */
        int w1 = mt8nr_rtengine_sbt_set_hit_function(tableA, 0, hDouble, 0);      /* visible in hit slot */
        int w2 = mt8nr_rtengine_sbt_set_callable_function(tableA, 0, hPass, 0);  /* intersection in callable slot */
        int w3 = mt8nr_rtengine_sbt_set_miss_function(tableA, 0, hPass, 0);      /* intersection in miss slot */
        int w4 = mt8nr_rtengine_sbt_set_hit_function(tableA, 99, hPass, 0);      /* out of range */
        int w5 = mt8nr_rtengine_sbt_set_hit_function(tableA, 0, (MT8RTFunctionHandle)(uintptr_t)0xBEEF, 0); /* bogus handle */
        int w6 = mt8nr_rtengine_sbt_set_record_user_data(tableA, 7, 0, 1);       /* bad kind */
        int w7 = mt8nr_rtengine_sbt_set_record_user_data(tableA, MT8NRE_SBT_REGION_MISS, 99, 1); /* out of range */
        expect(w1 == MT8NRE_ERR_STATE && w2 == MT8NRE_ERR_STATE && w3 == MT8NRE_ERR_STATE && w4 == MT8NRE_ERR_LIMIT &&
                   w5 == MT8NRE_ERR_STATE && w6 == MT8NRE_ERR_INVALID && w7 == MT8NRE_ERR_LIMIT,
               "record setters reject wrong-kind handles (hit<-visible rc=%d, callable<-intersection rc=%d, miss<-intersection rc=%d), bogus handle rc=%d, out-of-range rc=%d, bad kind rc=%d",
               w1, w2, w3, w5, w4, w6);
        /* Table B records: all-pass hit functions + callable/miss. */
        int b1 = mt8nr_rtengine_sbt_set_raygen_record(tableB, 0, 0xB0B0ull, NULL, NULL, NULL, err, sizeof(err));
        int b2 = mt8nr_rtengine_sbt_set_hit_function(tableB, 0, hPass, 0xBB00);
        int b3 = mt8nr_rtengine_sbt_set_hit_function(tableB, 1, hPass, 0xBB11);
        int b4 = mt8nr_rtengine_sbt_set_hit_signature(tableB, 2, MT8NRE_SBT_IF_SIGNATURE_DEFAULT, 0xBB22);
        int b5 = mt8nr_rtengine_sbt_set_hit_signature(tableB, 3, MT8NRE_SBT_IF_SIGNATURE_DEFAULT, 0xBB33);
        int b6 = mt8nr_rtengine_sbt_set_callable_function(tableB, 0, hDouble, 0xD0);
        int b7 = mt8nr_rtengine_sbt_set_callable_function(tableB, 1, hOffset, 0xD1);
        int b8 = mt8nr_rtengine_sbt_set_miss_function(tableB, 0, hMissNone, 0xE0);
        int b9 = mt8nr_rtengine_sbt_set_miss_function(tableB, 1, hMissAlt, 0xE1);
        expect(b1 == 0 && b2 == 0 && b3 == 0 && b4 == 0 && b5 == 0 && b6 == 0 && b7 == 0 && b8 == 0 && b9 == 0,
               "table B records populated (hit[0,1]=hit_pass, hit[2,3]=opaque; callable[0,1]; miss[0,1]; raygen[0]=0xB0B0)");
    }
    /* Bind device spans on tables A and B. */
    {
        MT8NRteSbtDeviceRegion spans[4];
        memset(spans, 0, sizeof(spans));
        for (int i = 0; i < 4; i++) spans[i].struct_size = (uint32_t)sizeof(MT8NRteSbtDeviceRegion);
        spans[0].kind = MT8NRE_SBT_REGION_RAYGEN; spans[0].device_address = rayBase; spans[0].stride = kSbtStride; spans[0].size = kSbtStride * 2;
        spans[1].kind = MT8NRE_SBT_REGION_MISS; spans[1].device_address = missBase; spans[1].stride = kSbtStride; spans[1].size = kSbtStride * 4;
        spans[2].kind = MT8NRE_SBT_REGION_HIT; spans[2].device_address = hitBase; spans[2].stride = kSbtStride; spans[2].size = kSbtStride * 4;
        spans[3].kind = MT8NRE_SBT_REGION_CALLABLE; spans[3].device_address = callBase; spans[3].stride = kSbtStride; spans[3].size = kSbtStride * 4;
        int bindRc = 0;
        for (int i = 0; i < 4; i++) bindRc |= mt8nr_rtengine_sbt_bind_device_region(tableA, &spans[i], err, sizeof(err));
        MT8NRteSbtTableInfo tia;
        mt8nr_rtengine_sbt_table_info(tableA, &tia);
        expect(bindRc == 0 && tia.bound_region_count == 4,
               "table A bound 4 engine SBT device spans (raygen@0x%llx, miss@0x%llx, hit@0x%llx, callable@0x%llx, stride=%llu)",
               (unsigned long long)rayBase, (unsigned long long)missBase, (unsigned long long)hitBase,
               (unsigned long long)callBase, (unsigned long long)kSbtStride);
        /* Bind table B's own spans sized to its capacities (raygen 1, miss 2, hit 4, callable 2). */
        MT8NRteSbtDeviceRegion spansB[4];
        memset(spansB, 0, sizeof(spansB));
        for (int i = 0; i < 4; i++) spansB[i].struct_size = (uint32_t)sizeof(MT8NRteSbtDeviceRegion);
        spansB[0].kind = MT8NRE_SBT_REGION_RAYGEN; spansB[0].device_address = rayBase + 0x20000; spansB[0].stride = kSbtStride; spansB[0].size = kSbtStride * 1;
        spansB[1].kind = MT8NRE_SBT_REGION_MISS; spansB[1].device_address = missBase + 0x20000; spansB[1].stride = kSbtStride; spansB[1].size = kSbtStride * 2;
        spansB[2].kind = MT8NRE_SBT_REGION_HIT; spansB[2].device_address = hitBase + 0x20000; spansB[2].stride = kSbtStride; spansB[2].size = kSbtStride * 4;
        spansB[3].kind = MT8NRE_SBT_REGION_CALLABLE; spansB[3].device_address = callBase + 0x20000; spansB[3].stride = kSbtStride; spansB[3].size = kSbtStride * 2;
        int bindB = 0;
        for (int i = 0; i < 4; i++) bindB |= mt8nr_rtengine_sbt_bind_device_region(tableB, &spansB[i], err, sizeof(err));
        expect(bindB == 0, "table B bound its own 4 device spans at +0x20000 (sized to raygen 1 / miss 2 / hit 4 / callable 2)");
        /* Invalid span bindings. */
        MT8NRteSbtDeviceRegion badSpan, dupSpan;
        memset(&badSpan, 0, sizeof(badSpan));
        badSpan.struct_size = (uint32_t)sizeof(badSpan);
        badSpan.kind = MT8NRE_SBT_REGION_HIT; badSpan.device_address = 0; badSpan.stride = 64; badSpan.size = 64;
        int v1 = mt8nr_rtengine_sbt_bind_device_region(tableA, &badSpan, err, sizeof(err));
        badSpan.device_address = sbtBase + 0x3F000; badSpan.stride = 12; badSpan.size = 24;
        int v2 = mt8nr_rtengine_sbt_bind_device_region(tableA, &badSpan, err, sizeof(err));
        badSpan.stride = 64; badSpan.size = 100;
        int v3 = mt8nr_rtengine_sbt_bind_device_region(tableA, &badSpan, err, sizeof(err));
        badSpan.device_address = sbtBase + 0x3F000; badSpan.stride = 64; badSpan.size = 256; badSpan.first_record = 2; /* 2+4 > 4 */
        int v4 = mt8nr_rtengine_sbt_bind_device_region(tableA, &badSpan, err, sizeof(err));
        memset(&dupSpan, 0, sizeof(dupSpan));
        dupSpan.kind = MT8NRE_SBT_REGION_HIT; dupSpan.device_address = hitBase + 128; dupSpan.stride = 64; dupSpan.size = 64; dupSpan.first_record = 2;
        int v5 = mt8nr_rtengine_sbt_bind_device_region(tableA, &dupSpan, err, sizeof(err));
        int v6 = mt8nr_rtengine_sbt_unbind_device_region(tableA, MT8NRE_SBT_REGION_HIT, 0x1234, err, sizeof(err));
        int v7 = mt8nr_rtengine_sbt_bind_device_region(tableA, &badSpan, err, sizeof(err));
        (void)v7;
        expect(v1 == MT8NRE_ERR_INVALID && v2 == MT8NRE_ERR_INVALID && v3 == MT8NRE_ERR_INVALID && v4 == MT8NRE_ERR_LIMIT &&
                   v5 == MT8NRE_ERR_EXISTS && v6 == MT8NRE_ERR_NOT_FOUND,
               "span binding validation: addr0 rc=%d stride12 rc=%d size100 rc=%d capacity overflow rc=%d overlap rc=%d unbind-missing rc=%d",
               v1, v2, v3, v4, v5, v6);
    }

    /* ================================================================== */
    /* 6. Trace preparation: ray data, argtables, buffers                  */
    /* ================================================================== */
    id<MTLBuffer> rawRaysBuf = resident_buf(rt, dev, NULL, sizeof(EngineRay) * 4, "rays-main", err, sizeof(err));
    id<MTLBuffer> rawOutBuf = resident_buf(rt, dev, NULL, sizeof(EngineHit) * 4, "out-main", err, sizeof(err));
    id<MTLBuffer> rawCountBuf = resident_buf(rt, dev, NULL, 16, "count-main", err, sizeof(err));
    id<MTLBuffer> inflightOutBuf = resident_buf(rt, dev, NULL, sizeof(EngineHit) * 4, "out-inflight", err, sizeof(err));
    id<MTLBuffer> plainRaysBuf = resident_buf(rt, dev, NULL, sizeof(EngineRay) * 2, "rays-plain", err, sizeof(err));
    id<MTLBuffer> plainOutBuf = resident_buf(rt, dev, NULL, sizeof(EngineHit) * 2, "out-plain", err, sizeof(err));
    id<MTLBuffer> plainCountBuf = resident_buf(rt, dev, NULL, 16, "count-plain", err, sizeof(err));
    id<MTLBuffer> threadsArgsBuf = resident_buf(rt, dev, NULL, 64, "indirect-threads-args", err, sizeof(err));
    id<MTLBuffer> tgArgsBuf = resident_buf(rt, dev, NULL, 64, "indirect-tg-args", err, sizeof(err));
    id<MTLBuffer> spinCountBuf = resident_buf(rt, dev, NULL, 64 * 4 + 16, "spin-counters", err, sizeof(err));
    id<MTLBuffer> spinItersBuf = resident_buf(rt, dev, NULL, 16, "spin-iters", err, sizeof(err));
    if (!rawRaysBuf || !rawOutBuf || !rawCountBuf || !inflightOutBuf || !plainRaysBuf || !plainOutBuf || !plainCountBuf ||
        !threadsArgsBuf || !tgArgsBuf || !spinCountBuf || !spinItersBuf) {
        expect(NO, "trace buffers failed: %s", err);
        return 1;
    }
    {
        EngineRay rays[4] = {
            make_ray(0, 0, -1, 0, 0, 1, 0, 1),   /* ray0: near geom0 iff IFT[0]=pass; hits at t=1; callable[0]=6, miss[1]=42 */
            make_ray(5, 0, -1, 0, 0, 1, 1, 0),   /* ray1: far geom1 via IFT[1]=pass at t=4; callable[1]=13, miss[0]=0 */
            make_ray(0, 0, -1, 0, 1, 0, 1, 1),   /* ray2: parallel miss */
            make_ray(9, 9, -1, 0, 0, 1, 0, 0),   /* ray3: outside miss */
        };
        memcpy(rawRaysBuf.contents, rays, sizeof(rays));
        memcpy(inflightOutBuf.contents, rays, 0);
        uint32_t c4 = 4;
        memcpy(rawCountBuf.contents, &c4, sizeof(c4));
        EngineRay prays[2] = {
            make_ray(0, 0, -1, 0, 0, 1, 0, 0),   /* hits opaque triangle at t=1 */
            make_ray(9, 9, -1, 0, 0, 1, 0, 0),   /* miss */
        };
        memcpy(plainRaysBuf.contents, prays, sizeof(prays));
        uint32_t c2 = 2;
        memcpy(plainCountBuf.contents, &c2, sizeof(c2));
        MTLDispatchThreadsIndirectArguments ta;
        memset(&ta, 0, sizeof(ta));
        ta.threadsPerGrid[0] = 4; ta.threadsPerGrid[1] = 1; ta.threadsPerGrid[2] = 1;
        ta.threadsPerThreadgroup[0] = 4; ta.threadsPerThreadgroup[1] = 1; ta.threadsPerThreadgroup[2] = 1;
        memcpy(threadsArgsBuf.contents, &ta, sizeof(ta));
        MTLDispatchThreadgroupsIndirectArguments ga;
        memset(&ga, 0, sizeof(ga));
        ga.threadgroupsPerGrid[0] = 1; ga.threadgroupsPerGrid[1] = 1; ga.threadgroupsPerGrid[2] = 1;
        memcpy(tgArgsBuf.contents, &ga, sizeof(ga));
        memset(spinCountBuf.contents, 0, spinCountBuf.length);
        uint32_t iters = 300000;
        memcpy(spinItersBuf.contents, &iters, sizeof(iters));
    }
    /* Raw bridged MTL4ArgumentTable (models primary renderer's argument table). */
    id<MTL4ArgumentTable> rawArg = nil, rawPlainArg = nil;
    {
        NSError *ate = nil;
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        atd.maxTextureBindCount = 2;
        atd.maxSamplerStateBindCount = 2;
        atd.initializeBindings = YES;
        atd.label = @"engine-selftest-raw-arg";
        rawArg = [dev newArgumentTableWithDescriptor:atd error:&ate];
        rawPlainArg = [dev newArgumentTableWithDescriptor:atd error:&ate];
        if (rawArg) {
            [rawArg setAddress:rawRaysBuf.gpuAddress atIndex:4];
            [rawArg setAddress:rawOutBuf.gpuAddress atIndex:5];
            [rawArg setAddress:rawCountBuf.gpuAddress atIndex:6];
        }
        if (rawPlainArg) {
            [rawPlainArg setAddress:plainRaysBuf.gpuAddress atIndex:1];
            [rawPlainArg setAddress:plainOutBuf.gpuAddress atIndex:2];
            [rawPlainArg setAddress:plainCountBuf.gpuAddress atIndex:3];
        }
        expect(rawArg != nil && rawPlainArg != nil, "caller-owned bridged MTL4ArgumentTables created (16 buffer bindings) with ray/output/count addresses bound");
    }
    MT8RTArgTable rtArgs = NULL;
    {
        int arc = mt8_rt_argtable_create(rt, 16, 2, 2, &rtArgs, err, sizeof(err));
        if (arc == MT8_RT_OK) {
            arc = mt8_rt_argtable_set_buffer_address(rtArgs, 4, rawRaysBuf.gpuAddress);
            arc = arc ?: mt8_rt_argtable_set_buffer_address(rtArgs, 5, rawOutBuf.gpuAddress);
            arc = arc ?: mt8_rt_argtable_set_buffer_address(rtArgs, 6, rawCountBuf.gpuAddress);
        }
        expect(arc == MT8_RT_OK && rtArgs != NULL, "RT-owned MT8RTArgTable created (16 buffers) with caller buffer addresses bound");

        MT8RTArgTable spinArgs = NULL;
        MT8RTArgTable plainArgs = NULL;
        int src2 = mt8_rt_argtable_create(rt, 8, 0, 0, &spinArgs, err, sizeof(err));
        if (src2 == MT8_RT_OK) {
            src2 = mt8_rt_argtable_set_buffer_address(spinArgs, 0, spinCountBuf.gpuAddress);
            src2 = src2 ?: mt8_rt_argtable_set_buffer_address(spinArgs, 1, spinItersBuf.gpuAddress);
        }
        int prc2 = mt8_rt_argtable_create(rt, 8, 0, 0, &plainArgs, err, sizeof(err));
        if (prc2 == MT8_RT_OK) {
            prc2 = mt8_rt_argtable_set_buffer_address(plainArgs, 1, plainRaysBuf.gpuAddress);
            prc2 = prc2 ?: mt8_rt_argtable_set_buffer_address(plainArgs, 2, plainOutBuf.gpuAddress);
            prc2 = prc2 ?: mt8_rt_argtable_set_buffer_address(plainArgs, 3, plainCountBuf.gpuAddress);
        }
        if (!expect(src2 == MT8_RT_OK && prc2 == MT8_RT_OK && spinArgs && plainArgs, "spin + plain RT argtables created%s", (src2 || prc2) ? err : ""))
            return 1;

        /* ============================================================== */
        /* 7. Region resolution validation + trace T1/T2/T3/T4            */
        /* ============================================================== */
        MT8NRteSbtRegions fullRegions;
        memset(&fullRegions, 0, sizeof(fullRegions));
        fullRegions.region[0].device_address = rayBase; fullRegions.region[0].stride = kSbtStride; fullRegions.region[0].size = kSbtStride;
        fullRegions.region[1].device_address = missBase; fullRegions.region[1].stride = kSbtStride; fullRegions.region[1].size = kSbtStride * 4;
        fullRegions.region[2].device_address = hitBase; fullRegions.region[2].stride = kSbtStride; fullRegions.region[2].size = kSbtStride * 4;
        fullRegions.region[3].device_address = callBase; fullRegions.region[3].stride = kSbtStride; fullRegions.region[3].size = kSbtStride * 4;

        MT8NRteSbtTableInfo tiCur;
        memset(&tiCur, 0, sizeof(tiCur));
        mt8nr_rtengine_sbt_table_info(tableA, &tiCur);
        MT8NRteTraceResult tr;
        memset(&tr, 0, sizeof(tr));
        MT8NRteSbtResolved pre;
        int prc = mt8nr_rtengine_sbt_resolve_regions(tableA, &fullRegions, 0, &pre, err, sizeof(err));
        expect(prc == MT8NRE_OK && pre.mode == MT8NRE_SBT_RESOLVE_EXPLICIT && pre.raygen_index == 0 &&
                   pre.region[0].active == 1 && pre.region[0].base_record == 0 && pre.region[0].record_count == 1 && pre.region[0].mode == MT8NRE_SBT_MODE_KERNEL && pre.region[0].source == MT8NRE_SBT_REGION_EXPLICIT &&
                   pre.region[1].active == 1 && pre.region[1].base_record == 0 && pre.region[1].record_count == 4 && pre.region[1].mode == MT8NRE_SBT_MODE_VISIBLE_TABLE &&
                   pre.region[2].active == 1 && pre.region[2].base_record == 0 && pre.region[2].record_count == 4 && pre.region[2].mode == MT8NRE_SBT_MODE_INTERSECTION_TABLE &&
                   pre.region[3].active == 1 && pre.region[3].base_record == 0 && pre.region[3].record_count == 4 && pre.region[3].mode == MT8NRE_SBT_MODE_VISIBLE_TABLE &&
                   pre.hit_table_entries == 4 && pre.callable_table_entries == 4 && pre.miss_table_entries == 4 &&
                   pre.pipeline_token == 0x1001 && pre.pipeline_generation == 1 && pre.sbt_generation == tiCur.sbt_generation,
               "resolve_regions(full explicit): mode=EXPLICIT raygen(idx=%u base=%u cnt=%u) miss(cnt=%u mode=%u) hit(cnt=%u mode=%u) callable(cnt=%u mode=%u)",
               pre.raygen_index, pre.region[0].base_record, pre.region[0].record_count, pre.region[1].record_count,
               pre.region[1].mode, pre.region[2].record_count, pre.region[2].mode, pre.region[3].record_count, pre.region[3].mode);
        {
            /* Region geometry in metadata defaults: explicit full regions mirror supplied values. */
            MT8NRteSbtRegions offRegions = fullRegions;
            offRegions.region[1].device_address = missBase + kSbtStride; offRegions.region[1].size = kSbtStride * 2;   /* miss records [1,3) */
            offRegions.region[2].device_address = hitBase + kSbtStride;  offRegions.region[2].size = kSbtStride * 3;   /* hit records [1,4) */
            offRegions.region[3].device_address = callBase + 2 * kSbtStride; offRegions.region[3].size = kSbtStride * 2; /* callable records [2,4) */
            MT8NRteSbtResolved preOff;
            int oprc = mt8nr_rtengine_sbt_resolve_regions(tableA, &offRegions, 0, &preOff, err, sizeof(err));
            expect(oprc == MT8NRE_OK && preOff.mode == MT8NRE_SBT_RESOLVE_EXPLICIT && preOff.region[0].base_record == 0 &&
                       preOff.region[1].base_record == 1 && preOff.region[1].record_count == 2 &&
                       preOff.region[2].base_record == 1 && preOff.region[2].record_count == 3 &&
                       preOff.region[3].base_record == 2 && preOff.region[3].record_count == 2,
                   "resolve_regions(offset sub-regions): miss base=%u cnt=%u, hit base=%u cnt=%u, callable base=%u cnt=%u, raygen base=%u",
                   preOff.region[1].base_record, preOff.region[1].record_count, preOff.region[2].base_record, preOff.region[2].record_count,
                   preOff.region[3].base_record, preOff.region[3].record_count, preOff.region[0].base_record);

            /* Negative resolution validation. */
            MT8NRteSbtRegions bad = fullRegions;
            MT8NRteSbtResolved bo; char e[512];
            bad.region[1].stride = 32;
            int n1 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[1].device_address = missBase + 32; bad.region[1].size = kSbtStride;
            int n2 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[2].size = 100;
            int n3 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[2].device_address = sbtBase + 0x3F000;
            int n4 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[0].device_address = rayBase + 2 * kSbtStride; bad.region[0].size = kSbtStride;
            int n5 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[0].device_address = 0; bad.region[0].stride = 0; bad.region[0].size = 0;
            int n6 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[1].stride = 0;
            int n7 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            bad = fullRegions; bad.region[3].device_address = 0;
            int n8 = mt8nr_rtengine_sbt_resolve_regions(tableA, &bad, 0, &bo, e, sizeof(e));
            expect(n1 == MT8NRE_ERR_INVALID && n2 == MT8NRE_ERR_INVALID && n3 == MT8NRE_ERR_INVALID && n4 == MT8NRE_ERR_NOT_FOUND &&
                       n5 == MT8NRE_ERR_NOT_FOUND && n6 == MT8NRE_ERR_INVALID && n7 == MT8NRE_ERR_INVALID && n8 == MT8NRE_ERR_INVALID,
                   "region resolution rejects: stride mismatch rc=%d, unaligned offset rc=%d, size%%stride rc=%d, unmapped address rc=%d, unmapped raygen rc=%d, empty raygen rc=%d, zero stride rc=%d, zero address rc=%d",
                   n1, n2, n3, n4, n5, n6, n7, n8);
        }

        /* ---- T1: direct explicit full regions, wrapped bridged argument table ---- */
        {
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            to.expected_pipeline_generation = pinfo.generation;
            to.expected_tlas_generation = genTlasMain;
            to.expected_sbt_generation = tiCur.sbt_generation;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions,
                                                             4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            double gs = 0, ge = 0; int fb = 0; uint64_t ser = 0;
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T1-explicit-trace", &gs, &ge, &ser, &fb, err, sizeof(err)) : trc;
            const EngineHit *h = (const EngineHit *)rawOutBuf.contents;
            expect(trc == MT8NRE_OK && src2v == MT8NRE_OK && tr.trace_sequence == 1 && tr.pipeline_token == 0x1001 &&
                       tr.pipeline_generation == pinfo.generation && tr.tlas_token == 0x2002 && tr.tlas_generation == genTlasMain &&
                       tr.sbt_generation == tiCur.sbt_generation && tr.raygen_index == 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_TABLE_DEFAULTS) == 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_WRAPPED_ARGTABLE) != 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_HIT_TABLE_BOUND) != 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_CALLABLE_TABLE_BOUND) != 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_MISS_TABLE_BOUND) != 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_METADATA_BOUND) != 0 &&
                       tr.resolved.mode == MT8NRE_SBT_RESOLVE_EXPLICIT && tr.metadata_bound == 1 && tr.metadata_slot == 0 &&
                       tr.metadata_gpu_address != 0 && tr.hit_table_entries == 4 && tr.callable_table_entries == 4 &&
                       tr.miss_table_entries == 4 && tr.grid[0] == 4 && tr.grid[1] == 1 && tr.grid[2] == 1 && tr.indirect == 0 &&
                       tr.threads_per_threadgroup[0] >= 1 && tr.threads_per_threadgroup[1] == 1 && tr.threads_per_threadgroup[2] == 1,
                   "T1 direct trace on caller encoder (bridged argtable wrapped): rc=0 serial=%llu seq=%llu flags=0x%x tg=%ux%ux%u meta_slot=%u meta_gpu=0x%llx feedback=%d",
                   (unsigned long long)ser, (unsigned long long)tr.trace_sequence, tr.flags, tr.threads_per_threadgroup[0],
                   tr.threads_per_threadgroup[1], tr.threads_per_threadgroup[2], tr.metadata_slot,
                   (unsigned long long)tr.metadata_gpu_address, fb);
            expect(check_scene_results(h, NO, "T1"), "T1 GPU readback: ray0 miss (near geom rejected by IFT hit_reject), ray1 HIT t=4 geom=1 user=77 callable=13 miss=0, ray2/ray3 miss; metadata magic/raygen/entries match");
            expect(nearf(h[0].miss_value, 42.0f, 1e-5f) && h[0].meta_raygen_user == 0xFEEDFACEull &&
                       h[0].meta_hit_base == 0 && h[0].meta_hit_count == 4 && h[0].meta_callable_base == 0 &&
                       h[0].meta_callable_count == 4 && h[0].meta_miss_base == 0 && h[0].meta_miss_count == 4 &&
                       h[1].meta_hit_userdata == 0x2222ull && h[0].meta_raygen_index == 0,
                   "T1 GPU metadata: magic=0x%x raygen_index=%u user=0x%llx hit[base=%u cnt=%u] callable[base=%u cnt=%u] miss[base=%u cnt=%u] hit_user_data(geom1)=0x%llx",
                   h[0].meta_magic, h[0].meta_raygen_index, (unsigned long long)h[0].meta_raygen_user, h[0].meta_hit_base,
                   h[0].meta_hit_count, h[0].meta_callable_base, h[0].meta_callable_count, h[0].meta_miss_base,
                   h[0].meta_miss_count, (unsigned long long)h[1].meta_hit_userdata);
        }

        /* ---- T2: offset sub-regions (base records resolved from device addresses) ---- */
        {
            MT8NRteSbtRegions offRegions = fullRegions;
            offRegions.region[1].device_address = missBase + kSbtStride; offRegions.region[1].size = kSbtStride * 2;
            offRegions.region[2].device_address = hitBase + kSbtStride; offRegions.region[2].size = kSbtStride * 3;
            offRegions.region[3].device_address = callBase + 2 * kSbtStride; offRegions.region[3].size = kSbtStride * 2;
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &offRegions,
                                                             4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T2-offset-regions", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            const EngineHit *h = (const EngineHit *)rawOutBuf.contents;
            uint64_t metaGpu = (uint64_t)(uintptr_t)mt8nr_rtengine_sbt_table_metadata_buffer(tableA);
            (void)metaGpu;
            expect(trc == MT8NRE_OK && src2v == MT8NRE_OK && tr.trace_sequence == 2 &&
                       tr.resolved.mode == MT8NRE_SBT_RESOLVE_EXPLICIT &&
                       tr.resolved.region[1].base_record == 1 && tr.resolved.region[1].record_count == 2 &&
                       tr.resolved.region[2].base_record == 1 && tr.resolved.region[2].record_count == 3 &&
                       tr.resolved.region[3].base_record == 2 && tr.resolved.region[3].record_count == 2 &&
                       tr.resolved.region[2].device_address == hitBase + kSbtStride && tr.resolved.region[2].stride == kSbtStride &&
                       tr.resolved.region[2].size == kSbtStride * 3 && tr.metadata_slot == 1 &&
                       tr.raygen_index == 0 && check_scene_results(h, NO, "T2"),
                   "T2 offset SBT regions: resolved miss[1,3) hit[1,4) callable[2,4) raygen 0, metadata ring slot=%u, GPU hit/miss/callable/miss-table unchanged (ray1 hit t=4)",
                   tr.metadata_slot);
            expect(src2v == MT8NRE_OK && h[0].meta_hit_base == 1 && h[0].meta_hit_count == 3 &&
                       h[0].meta_callable_base == 2 && h[0].meta_callable_count == 2 &&
                       h[0].meta_miss_base == 1 && h[0].meta_miss_count == 2 &&
                       h[1].meta_hit_userdata == 0x3333ull,
                   "T2 GPU metadata reflects resolved offsets: hit[base=%u cnt=%u] callable[base=%u cnt=%u] miss[base=%u cnt=%u]; hit user_data lookup (base 1 + geom 1 -> record 2) = 0x%llx (expect 0x3333)",
                   h[0].meta_hit_base, h[0].meta_hit_count, h[0].meta_callable_base, h[0].meta_callable_count,
                   h[0].meta_miss_base, h[0].meta_miss_count, (unsigned long long)h[1].meta_hit_userdata);
        }

        /* ---- T3: regions NULL => table defaults ---- */
        {
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            to.expected_sbt_generation = tiCur.sbt_generation;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, NULL,
                                                             4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T3-table-defaults", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            const EngineHit *h = (const EngineHit *)rawOutBuf.contents;
            expect(trc == MT8NRE_OK && src2v == MT8NRE_OK && (tr.flags & MT8NRE_TRACE_RESULT_TABLE_DEFAULTS) != 0 &&
                       tr.resolved.mode == MT8NRE_SBT_RESOLVE_TABLE_DEFAULTS && tr.resolved.region[2].source == MT8NRE_SBT_REGION_TABLE_DEFAULT &&
                       tr.resolved.region[2].record_count == 4 && tr.resolved.region[1].record_count == 4 &&
                       tr.resolved.region[3].record_count == 4 && tr.resolved.region[0].record_count == 1 &&
                       check_scene_results(h, NO, "T3") && h[1].meta_hit_userdata == 0x2222ull,
                   "T3 regions=NULL uses table defaults: mode=TABLE_DEFAULTS counts 2/4/4/4 raygen idx=0, GPU scene matches, hit user data=0x%llx",
                   (unsigned long long)h[1].meta_hit_userdata);
        }

        /* ---- T4: explicit zeroed regions => table defaults; USE_TABLE_DEFAULTS ignores garbage ---- */
        {
            MT8NRteSbtRegions zeroRegions;
            memset(&zeroRegions, 0, sizeof(zeroRegions));
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &zeroRegions,
                                                             4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T4a-zero-regions", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            BOOL okA = (trc == 0 && src2v == 0 && tr.resolved.mode == MT8NRE_SBT_RESOLVE_TABLE_DEFAULTS &&
                        check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T4a"));
            /* Garbage non-zero regions with USE_TABLE_DEFAULTS must succeed and behave identically. */
            MT8NRteSbtRegions junk = fullRegions;
            junk.region[1].stride = 3; junk.region[2].device_address = 0xDEAD0000ull; junk.region[3].size = 7;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &junk, 4, 1, 1,
                                                         MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS,
                                                         &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T4b-use-defaults", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            BOOL okB = (trc == 0 && src2v == 0 && tr.resolved.mode == MT8NRE_SBT_RESOLVE_TABLE_DEFAULTS &&
                        (tr.flags & MT8NRE_TRACE_RESULT_TABLE_DEFAULTS) != 0 &&
                        check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T4b"));
            expect(okA && okB, "T4 all-zero regions and USE_TABLE_DEFAULTS with junk regions both resolve to full table defaults and trace correctly");
        }

        /* ---- T5: raygen record 1 overrides hit/callable/miss tables with table B + generation bump ---- */
        {
            MT8NRteSbtTableInfo tiBefore;
            mt8nr_rtengine_sbt_table_info(tableA, &tiBefore);
            int rrc = mt8nr_rtengine_sbt_set_raygen_record(tableA, 1, 0xCAFEBABEull,
                                                           mt8nr_rtengine_sbt_table_hit_table(tableB),
                                                           mt8nr_rtengine_sbt_table_callable_table(tableB),
                                                           mt8nr_rtengine_sbt_table_miss_table(tableB), err, sizeof(err));
            MT8NRteSbtTableInfo tiAfter;
            mt8nr_rtengine_sbt_table_info(tableA, &tiAfter);
            expect(rrc == MT8NRE_OK && tiAfter.sbt_generation == tiBefore.sbt_generation + 1 &&
                       tiAfter.raygen_records_explicit == 2,
                   "set_raygen_record(A, 1, overrides=B tables): sbt_generation %llu -> %llu, explicit raygen records=%u",
                   (unsigned long long)tiBefore.sbt_generation, (unsigned long long)tiAfter.sbt_generation,
                   tiAfter.raygen_records_explicit);
            /* Stale expected_sbt_generation (previous generation) must be rejected with ERR_STALE. */
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            to.expected_sbt_generation = tiBefore.sbt_generation;
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MT8NRteTraceResult trBad;
            int rStale = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions,
                                                                4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &trBad, err, sizeof(err));
            to.expected_sbt_generation = tiAfter.sbt_generation;
            MT8NRteSbtRegions ray1Regions = fullRegions;
            ray1Regions.region[0].device_address = rayBase + kSbtStride; /* raygen record 1 */
            ray1Regions.region[0].size = kSbtStride;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &ray1Regions,
                                                             4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T5-raygen-override", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            const EngineHit *h = (const EngineHit *)rawOutBuf.contents;
            expect(rStale == MT8NRE_ERR_STALE && trc == MT8NRE_OK && src2v == MT8NRE_OK &&
                       tr.raygen_index == 1 && tr.resolved.region[0].base_record == 1 && tr.resolved.region[0].record_count == 1 &&
                       check_scene_results(h, YES, "T5"),
                   "T5 raygen region offset -> record 1: stale sbt generation rejected rc=%d; trace resolves raygen_index=%u and dispatches with table-B hit overrides (ray0 now HIT t=1)",
                   rStale, tr.raygen_index);
            expect(src2v == MT8NRE_OK && h[0].meta_raygen_index == 1 && h[0].meta_raygen_user == 0xCAFEBABEull &&
                       h[0].meta_hit_base == 0 && h[0].meta_hit_count == 4 && h[0].meta_hit_entries == 4 &&
                       h[0].meta_miss_entries == 2 && h[1].meta_hit_userdata == 0x2222ull &&
                       nearf(h[1].distance, 4.0f, 1e-4f),
                   "T5 GPU metadata: raygen_index=%u user=0x%llx hit_entries=%u miss_entries=%u (override tables bound), geom1 hit user data=0x%llx (table A own records; overrides bind native tables only)",
                   h[0].meta_raygen_index, (unsigned long long)h[0].meta_raygen_user, h[0].meta_hit_entries,
                   h[0].meta_miss_entries, (unsigned long long)h[1].meta_hit_userdata);
        }

        /* ---- T6: explicit table B via opts.sbt_table with RT argtable (external) ---- */
        {
            MT8NRteSbtTableInfo tib;
            mt8nr_rtengine_sbt_table_info(tableB, &tib);
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.sbt_table = tableB;
            to.arg_table = rtArgs;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, NULL, 4, 1, 1,
                                                             MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T6-explicit-tableB", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            const EngineHit *h = (const EngineHit *)rawOutBuf.contents;
            expect(trc == MT8NRE_OK && src2v == MT8NRE_OK && (tr.flags & MT8NRE_TRACE_RESULT_EXTERNAL_ARGTABLE) != 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_WRAPPED_ARGTABLE) == 0 &&
                       tr.sbt_generation == tib.sbt_generation && tr.raygen_index == 0 && tr.hit_table_entries == 4 &&
                       tr.callable_table_entries == 2 && tr.miss_table_entries == 2 &&
                       check_scene_results(h, YES, "T6") && h[0].meta_raygen_user == 0xB0B0ull &&
                       h[0].meta_hit_userdata == 0xBB00ull && h[1].meta_hit_userdata == 0xBB11ull,
                   "T6 explicit opts.sbt_table=B with RT argtable (external): sbt_gen=%llu flags=0x%x entries h=%u c=%u m=%u; ray0 HIT t=1 -> hit user data 0x%llx/0x%llx",
                   (unsigned long long)tr.sbt_generation, tr.flags, tr.hit_table_entries, tr.callable_table_entries,
                   tr.miss_table_entries, (unsigned long long)h[0].meta_hit_userdata, (unsigned long long)h[1].meta_hit_userdata);
            expect(mt8nr_rtengine_sbt_default_table(te, 0x1001) == tableA,
                   "default SBT table for token 0x1001 is still table A after explicit table B trace");
        }

        /* ---- T7: stateless plain pipeline (token 0x1002 gen2) + opaque TLAS token 0x2004 ---- */
        MT8NRteSbtRegions zeroRegions;
        memset(&zeroRegions, 0, sizeof(zeroRegions));
        {
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawPlainArg;
            to.expected_pipeline_generation = genPlain2;
            to.expected_tlas_generation = genTlasOpaque;
            memset(plainOutBuf.contents, 0, plainOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1002, 0x2004, &zeroRegions, 2, 1, 1,
                                                             0, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T7-stateless-plain", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            const EngineHit *h = (const EngineHit *)plainOutBuf.contents;
            expect(trc == MT8NRE_OK && src2v == MT8NRE_OK && (tr.flags & MT8NRE_TRACE_RESULT_STATELESS) != 0 &&
                       (tr.flags & MT8NRE_TRACE_RESULT_WRAPPED_ARGTABLE) != 0 &&
                       tr.resolved.mode == MT8NRE_SBT_RESOLVE_NONE && tr.sbt_generation == 0 && tr.pipeline_generation == genPlain2 &&
                       tr.tlas_token == 0x2004 && tr.tlas_generation == genTlasOpaque && tr.metadata_bound == 0 &&
                       tr.metadata_slot == MT8NRE_SBT_METADATA_INVALID_SLOT && tr.hit_table_entries == 0 &&
                       h[0].type == 1 && nearf(h[0].distance, 1.0f, 1e-4f) && h[0].user_instance_id == 33 &&
                       h[1].type == 0 && nearf(h[0].callable_value, -2.0f, 1e-5f) && h[0].meta_magic == 0xDEADBEEFu,
                   "T7 stateless plain-kernel trace token 0x1002 (gen2) + opaque TLAS 0x2004: GPU hit t=1 user=33 / miss, flags=0x%x mode=NONE",
                   tr.flags);
            /* stateless pipeline + non-zero regions must be rejected */
            to.expected_pipeline_generation = genPlain2 - 1; /* stale pin for first call */
            id<MTL4CommandBuffer> cb2 = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            int rreg = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc2, 0x1002, 0x2004, &fullRegions, 2, 1, 1,
                                                              0, &to, &tr, err, sizeof(err));
            /* expected_pipeline_generation=1 vs live gen2 already rejects stale; fix expectations for THIS check: */
            [enc2 endEncoding];
            [cb2 endCommandBuffer];
            (void)rreg;
            /* Re-run without expected generation pin: must hit the "no native SBT table" error. */
            to.expected_pipeline_generation = 0;
            to.expected_tlas_generation = genTlasOpaque;
            cb2 = te_cb_begin(dev, sharedRS);
            enc2 = [cb2 computeCommandEncoder];
            int rreg2 = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc2, 0x1002, 0x2004, &fullRegions, 2, 1, 1,
                                                               0, &to, &tr, err, sizeof(err));
            [enc2 endEncoding];
            [cb2 endCommandBuffer];
            expect(rreg == MT8NRE_ERR_STALE && rreg2 == MT8NRE_ERR_NOT_FOUND,
                   "T7b stateless pipeline rejects stale expected pipeline generation (rc=%d) and non-zero SBT regions without a table (rc=%d)",
                   rreg, rreg2);
            to.expected_pipeline_generation = genPlain2;
        }

        /* ---- T8: metadata flag error on table with metadata index 0 (table C) ---- */
        {
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.sbt_table = tableC;
            to.bridged_argument_table = (__bridge void *)rawArg;
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int rmeta = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1002, 0x2004, NULL, 2, 1, 1,
                                                               MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            expect(rmeta == MT8NRE_ERR_INVALID, "BIND_METADATA on a pipeline whose layout.sbt_metadata_buffer_index==0 is rejected rc=%d", rmeta);
            mt8nr_rtengine_sbt_table_destroy(tableC);
            MT8NRteSbtTableInfo deadInfo;
            int dead = mt8nr_rtengine_sbt_table_info(tableC, &deadInfo);
            expect(dead == MT8NRE_ERR_STATE, "destroyed SBT table handle rejected safely rc=%d", dead);
            tableC = NULL;
        }

        /* ---- T9: negative trace options / token checks ---- */
        {
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            void *eptr = (__bridge void *)enc;
            MT8NRteTraceOptions good;
            memset(&good, 0, sizeof(good));
            good.struct_size = (uint32_t)sizeof(good);
            good.bridged_argument_table = (__bridge void *)rawArg;
            MT8NRteTraceOptions o2;
            MT8NRteTraceResult trn;
            int n1 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, NULL, &trn, err, sizeof(err));
            o2 = good; o2.bridged_argument_table = NULL;
            int n2b = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            o2 = good; o2.arg_table = rtArgs;
            int n2c = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            o2 = good; o2.flags = 1;
            int n2d = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            int n3 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, 0x40000000u, &good, &trn, err, sizeof(err));
            int n4 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_NO_SBT_BINDINGS, &good, &trn, err, sizeof(err));
            int n5 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_THREADGROUPS | MT8NRE_TRACE_FLAG_INDIRECT_THREADS, &good, &trn, err, sizeof(err));
            int n6 = mt8nr_rtengine_record_trace_on_encoder(te, NULL, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &good, &trn, err, sizeof(err));
            int n7 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 0, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &good, &trn, err, sizeof(err));
            int n8 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x9999, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &good, &trn, err, sizeof(err));
            int n9 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2001, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &good, &trn, err, sizeof(err));
            int n10 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x7777, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &good, &trn, err, sizeof(err));
            o2 = good; o2.expected_pipeline_generation = 77;
            int n11 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            o2 = good; o2.expected_tlas_generation = 77;
            int n12 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            o2 = good; o2.expected_sbt_generation = 77;
            int n13 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            o2 = good; o2.sbt_table = tableA; o2.threads_per_threadgroup[0] = 100000u; o2.threads_per_threadgroup[1] = 1; o2.threads_per_threadgroup[2] = 1;
            int n14 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            o2 = good; o2.sbt_table = tableA;
            int n15 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1002, 0x2004, NULL, 2, 1, 1, 0, &o2, &trn, err, sizeof(err));
            o2 = good; o2.expected_tlas_generation = 1;
            int n16 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_KEEP_SCENE, &o2, &trn, err, sizeof(err));
            o2 = good; o2.bridged_argument_table = NULL; o2.arg_table = (MT8RTArgTable)te;
            int n17 = mt8nr_rtengine_record_trace_on_encoder(te, eptr, 0x1001, 0x2002, &fullRegions, 4, 1, 1, MT8NRE_TRACE_FLAG_BIND_METADATA, &o2, &trn, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            expect(n1 == MT8NRE_ERR_INVALID && n2b == MT8NRE_ERR_INVALID && n2c == MT8NRE_ERR_INVALID && n2d == MT8NRE_ERR_INVALID &&
                       n3 == MT8NRE_ERR_INVALID && n4 == MT8NRE_ERR_INVALID && n5 == MT8NRE_ERR_INVALID && n6 == MT8NRE_ERR_INVALID &&
                       n7 == MT8NRE_ERR_INVALID && n8 == MT8NRE_ERR_NOT_FOUND && n9 == MT8NRE_ERR_INVALID && n10 == MT8NRE_ERR_NOT_FOUND &&
                       n11 == MT8NRE_ERR_STALE && n12 == MT8NRE_ERR_STALE && n13 == MT8NRE_ERR_STALE && n14 == MT8NRE_ERR_INVALID &&
                       n15 == MT8NRE_ERR_STATE && n16 == MT8NRE_ERR_INVALID && n17 == MT8NRE_ERR_STATE,
                   "trace validation rejects: null opts=%d no-argtable=%d both-argtables=%d opts.flags=%d unknown-flag=%d metadata+no-sbt=%d indirect-flag-on-direct=%d null-encoder=%d zero-width=%d",
                   n1, n2b, n2c, n2d, n3, n4, n5, n6, n7);
            expect(n8 == MT8NRE_ERR_NOT_FOUND && n9 == MT8NRE_ERR_INVALID && n10 == MT8NRE_ERR_NOT_FOUND &&
                       n11 == MT8NRE_ERR_STALE && n12 == MT8NRE_ERR_STALE && n13 == MT8NRE_ERR_STALE && n14 == MT8NRE_ERR_INVALID &&
                       n15 == MT8NRE_ERR_STATE && n16 == MT8NRE_ERR_INVALID && n17 == MT8NRE_ERR_STATE,
                   "token/option validation rejects: unknown pipeline=%d BLAS-as-TLAS=%d unknown TLAS=%d expected-pipeline-stale=%d expected-tlas-stale=%d expected-sbt-stale=%d oversized-tg=%d mismatched-table-token=%d keep-scene+expected-tlas=%d bogus-argtable=%d",
                   n8, n9, n10, n11, n12, n13, n14, n15, n16, n17);
        }

        /* ============================================================== */
        /* 8. Accel token replacement, generations, completion-safe retire */
        /* ============================================================== */
        /* Replace token 0x2002 (tlasMain gen1, idle) with tlasAlt -> gen2. */
        {
            int rrc = mt8nr_rtengine_register_accel(te, 0x2002, tlasAlt, MT8NRE_ACCEL_REGISTER_REPLACE, err, sizeof(err));
            MT8NRteAccelInfo ai2; memset(&ai2, 0, sizeof(ai2));
            int irc = mt8nr_rtengine_accel_info(te, 0x2002, &ai2);
            expect(rrc == MT8NRE_OK && irc == MT8NRE_OK && ai2.kind == MT8NRE_ACCEL_KIND_TLAS && ai2.generation > 1 &&
                       ai2.gpu_resource_id != 0,
                   "register_accel REPLACE token 0x2002 with tlasAlt: new TLAS generation=%llu (old retired completion-safely)", (unsigned long long)ai2.generation);
            tlasAlt = NULL; /* handle consumed by registration */
            /* Trace pinned to old generation must fail stale; pinned to new generation succeeds. */
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            to.expected_tlas_generation = ai2.generation - 1;
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MT8NRteTraceResult trs;
            int stale = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 4, 1, 1,
                                                               MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &trs, err, sizeof(err));
            to.expected_tlas_generation = ai2.generation;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 4, 1, 1,
                                                             MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T8-replaced-tlas", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            expect(stale == MT8NRE_ERR_STALE && trc == MT8NRE_OK && src2v == MT8NRE_OK && tr.tlas_generation == ai2.generation &&
                       check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T8"),
                   "TLAS token 0x2002 after replacement: old generation pinned trace rejected rc=%d, new generation %llu trace OK + scene verified",
                   stale, (unsigned long long)tr.tlas_generation);
            /* Wrong-generation query for a never-issued generation. */
            MT8NRteAccelRetireInfo bogus;
            int bgen = mt8nr_rtengine_accel_generation_state(te, 999999, &bogus);
            expect(bgen == MT8NRE_ERR_NOT_FOUND, "accel_generation_state rejects never-issued generation rc=%d", bgen);
        }
        /* Now perform an in-flight commit (trace of the scene + spin kernel) and unregister
         * token 0x2002 while it is still executing. */
        {
            MT8NRteAccelInfo ai2; memset(&ai2, 0, sizeof(ai2));
            mt8nr_rtengine_accel_info(te, 0x2002, &ai2);
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            memset(spinCountBuf.contents, 0, spinCountBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 4, 1, 1,
                                                             MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            MT8NRteTraceOptions spinOpts;
            memset(&spinOpts, 0, sizeof(spinOpts));
            spinOpts.struct_size = (uint32_t)sizeof(spinOpts);
            spinOpts.arg_table = spinArgs;
            MT8NRteTraceResult spinRes;
            int sprc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1004, 0, NULL, 64, 1, 1,
                                                              MT8NRE_TRACE_FLAG_KEEP_SCENE, &spinOpts, &spinRes, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            uint64_t serial = 0;
            int crc = te_commit_note(te, queue, cb, &serial, err, sizeof(err));
            uint64_t retireSerial = 0;
            int urc = mt8nr_rtengine_unregister_accel(te, 0x2002, &retireSerial, err, sizeof(err));
            MT8NRteAccelRetireInfo st2; memset(&st2, 0, sizeof(st2));
            int s2rc = mt8nr_rtengine_accel_generation_state(te, ai2.generation, &st2);
            MT8NRteAccelInfo gone; memset(&gone, 0, sizeof(gone));
            int gonerc = mt8nr_rtengine_accel_info(te, 0x2002, &gone);
            MT8NRteContextInfo qinfo; memset(&qinfo, 0, sizeof(qinfo));
            mt8nr_rtengine_context_query(te, &qinfo);
            /* Preserved checkpoint: the engine bridge's zero-serial retire record is marked finalized in
             * engine bookkeeping; the B6 core still keeps the acceleration structure alive until the next
             * note_commit binds its sentinel serial. */
            expect(trc == MT8NRE_OK && sprc == MT8NRE_OK && crc == MT8NRE_OK && urc == MT8NRE_OK && retireSerial == 0 &&
                       s2rc == MT8NRE_OK && st2.state == MT8NRE_RETIRE_STATE_FINALIZED && st2.retire_serial == 0 &&
                       gonerc == MT8NRE_ERR_NOT_FOUND && qinfo.live_accel_tokens == 3,
                   "in-flight retire: trace+spin committed (note_commit serial=%llu), unregister_accel retires token 0x2002 with deferred sentinel (token gone rc=%d, generation %llu engine FINALIZED, live tokens=%u)",
                   (unsigned long long)serial, gonerc, (unsigned long long)st2.generation, qinfo.live_accel_tokens);
            int wrc = mt8nr_rtengine_wait_serial(te, serial, 20000, err, sizeof(err));
            uint64_t reaped = 0;
            int rrc2 = mt8nr_rtengine_reap(te, &reaped, err, sizeof(err));
            MT8NRteAccelRetireInfo st2b; memset(&st2b, 0, sizeof(st2b));
            int s2rcb = mt8nr_rtengine_accel_generation_state(te, ai2.generation, &st2b);
            const EngineHit *h = (const EngineHit *)rawOutBuf.contents;
            const uint32_t *cnt = (const uint32_t *)spinCountBuf.contents;
            expect(wrc == MT8NRE_OK && rrc2 == MT8NRE_OK && s2rcb == MT8NRE_OK && st2b.state == MT8NRE_RETIRE_STATE_FINALIZED &&
                       mt8nr_rtengine_completed_serial(te) >= serial && check_scene_results(h, NO, "in-flight") &&
                       cnt[0] == 0 && cnt[64] != 0,
                   "wait_serial(%llu) + reap -> generation %llu FINALIZED, in-flight trace result preserved (ray1 hit t=4, user=77), spin kernel executed (counter[64]=%u), completion serial=%llu",
                   (unsigned long long)serial, (unsigned long long)st2b.generation, cnt[64], (unsigned long long)mt8nr_rtengine_completed_serial(te));
            /* note_commit serials have no MTL4CommitFeedback handler -> NOT_READY (expected). */
            double a = 0, b = 0; char ferr[256];
            int fbn = mt8nr_rtengine_commit_feedback(te, serial, &a, &b, ferr, sizeof(ferr));
            expect(fbn == MT8NRE_NOT_READY, "commit_feedback for caller-committed note_commit serial reports NOT_READY (no feedback handler attached) rc=%d", fbn);
        }
        /* Re-register token 0x2002 with tlasMain2 (fresh TLAS handle) -> generation must advance. */
        {
            int rrc = mt8nr_rtengine_register_accel(te, 0x2002, tlasMain2, 0, err, sizeof(err));
            MT8NRteAccelInfo ai3; memset(&ai3, 0, sizeof(ai3));
            int irc = mt8nr_rtengine_accel_info(te, 0x2002, &ai3);
            tlasMain2 = NULL;
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            to.expected_tlas_generation = ai3.generation - 1;
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MT8NRteTraceResult trs;
            int stale = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 4, 1, 1,
                                                               MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &trs, err, sizeof(err));
            to.expected_tlas_generation = ai3.generation;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 4, 1, 1,
                                                             MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T9-reregistered-tlas", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            expect(rrc == MT8NRE_OK && irc == MT8NRE_OK && ai3.generation >= 5 && ai3.gpu_resource_id != 0 &&
                       stale == MT8NRE_ERR_STALE && trc == MT8NRE_OK && src2v == MT8NRE_OK &&
                       check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T9"),
                   "re-register token 0x2002 with fresh TLAS -> generation %llu (context-monotonic); previous-generation pinned trace rejected rc=%d; new generation traces scene correctly",
                   (unsigned long long)ai3.generation, stale);
        }

        /* ============================================================== */
        /* 9. Special trace variants: THREADGROUPS / indirect / metadata  */
        /* ============================================================== */
        {
            MT8NRteTraceOptions to;
            memset(&to, 0, sizeof(to));
            to.struct_size = (uint32_t)sizeof(to);
            to.bridged_argument_table = (__bridge void *)rawArg;
            to.threads_per_threadgroup[0] = 4; to.threads_per_threadgroup[1] = 1; to.threads_per_threadgroup[2] = 1;

            /* 9a. direct threadgroups: 1 group of 4 threads. */
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int trc = mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 1, 1, 1,
                                                             MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_THREADGROUPS, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = trc == 0 ? te_submit_wait(te, queue, cb, NULL, "T10-threadgroups", NULL, NULL, NULL, NULL, err, sizeof(err)) : trc;
            expect(trc == MT8NRE_OK && src2v == MT8NRE_OK && tr.grid[0] == 1 && tr.grid[1] == 1 && tr.grid[2] == 1 &&
                       tr.threads_per_threadgroup[0] == 4 && tr.indirect == 0 && check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T10"),
                   "T10 direct THREADGROUPS dispatch (grid 1x1x1 tg 4x1x1) reproduces scene hit/miss/callable/miss-table results");

            /* 9b. indirect dispatchThreadsWithIndirectBuffer (GPU grid 4x1x1, tg 4x1x1). */
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            int irc = mt8nr_rtengine_record_trace_indirect_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions,
                                                                      threadsArgsBuf.gpuAddress,
                                                                      MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_INDIRECT_THREADS,
                                                                      &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            src2v = irc == 0 ? te_submit_wait(te, queue, cb, NULL, "T11a-indirect-threads", NULL, NULL, NULL, NULL, err, sizeof(err)) : irc;
            BOOL okA = (irc == MT8NRE_OK && src2v == MT8NRE_OK && tr.indirect == 1 && (tr.flags & MT8NRE_TRACE_RESULT_INDIRECT) != 0 &&
                         tr.grid[0] == 0 && tr.grid[1] == 0 && tr.grid[2] == 0 && tr.threads_per_threadgroup[0] == 4 &&
                         check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T11a"));

            /* 9c. indirect dispatchThreadgroupsWithIndirectBuffer (GPU threadgroups 1x1x1, tg 4x1x1). */
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            irc = mt8nr_rtengine_record_trace_indirect_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions,
                                                                  tgArgsBuf.gpuAddress,
                                                                  MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS,
                                                                  &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            src2v = irc == 0 ? te_submit_wait(te, queue, cb, NULL, "T11b-indirect-tg", NULL, NULL, NULL, NULL, err, sizeof(err)) : irc;
            BOOL okB = (irc == MT8NRE_OK && src2v == MT8NRE_OK && tr.indirect == 1 &&
                        check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T11b"));
            expect(okA && okB, "T11 GPU-driven indirect traces on caller encoder: dispatchThreadsWithIndirectBuffer (4x1x1) and dispatchThreadgroupsWithIndirectBuffer (1x1x1 tg 4x1x1) reproduce the scene");
            /* indirect flag errors */
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            int e1 = mt8nr_rtengine_record_trace_indirect_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions,
                                                                     threadsArgsBuf.gpuAddress,
                                                                     MT8NRE_TRACE_FLAG_INDIRECT_THREADS | MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS,
                                                                     &to, &tr, err, sizeof(err));
            int e2 = mt8nr_rtengine_record_trace_indirect_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 0,
                                                                     MT8NRE_TRACE_FLAG_INDIRECT_THREADS, &to, &tr, err, sizeof(err));
            int e3 = mt8nr_rtengine_record_trace_indirect_on_encoder(te, (__bridge void *)enc, 0x1001, 0x2002, &fullRegions, 2,
                                                                     MT8NRE_TRACE_FLAG_INDIRECT_THREADS, &to, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            expect(e1 == MT8NRE_ERR_INVALID && e2 == MT8NRE_ERR_INVALID && e3 == MT8NRE_ERR_INVALID,
                   "indirect trace validation: both INDIRECT flags rc=%d, zero address rc=%d, unaligned address rc=%d", e1, e2, e3);
        }

        /* ============================================================== */
        /* 10. Callback-style engine trace entry + hub ABI mirroring       */
        /* ============================================================== */
        {
            /* Static ABI views: MT8HubTraceRays regions array == MT8NRteSbtRegions. */
            MT8HubTraceRays hub;
            memset(&hub, 0, sizeof(hub));
            for (int k = 0; k < 4; k++) hub.regions[k].device_address = fullRegions.region[k].device_address;
            for (int k = 0; k < 4; k++) hub.regions[k].stride = fullRegions.region[k].stride;
            for (int k = 0; k < 4; k++) hub.regions[k].size = fullRegions.region[k].size;
            hub.width = 4; hub.height = 1; hub.depth = 1;
            MT8NRteEngineTraceCall call;
            memset(&call, 0, sizeof(call));
            call.struct_size = (uint32_t)sizeof(call);
            call.op = MT8NRE_ENGINE_TRACE_DIRECT;
            call.pipeline_token = 0x1001;
            call.tlas_token = 0x2002;
            memcpy(&call.regions, hub.regions, sizeof(call.regions));
            call.width = hub.width; call.height = hub.height; call.depth = hub.depth;
            call.flags = MT8NRE_TRACE_FLAG_BIND_METADATA;
            call.bridged_argument_table = (__bridge void *)rawArg;
            call.threads_per_threadgroup[0] = 4; call.threads_per_threadgroup[1] = 1; call.threads_per_threadgroup[2] = 1;

            CbState bst;
            memset(&bst, 0, sizeof(bst));
            bst.lastRc = -999;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            id<MTL4CommandBuffer> cb = te_cb_begin(dev, sharedRS);
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            int erc = mt8nr_rtengine_record_engine_trace_on_encoder(te, (__bridge void *)enc, &call,
                cb_will, &bst, cb_did, &bst, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            int src2v = erc == 0 ? te_submit_wait(te, queue, cb, NULL, "T12-engine-direct", NULL, NULL, NULL, NULL, err, sizeof(err)) : erc;
            expect(erc == MT8NRE_OK && src2v == MT8NRE_OK && bst.willCalls == 1 && bst.didCalls == 1 && bst.lastRc == 0 &&
                       bst.lastSeq == tr.trace_sequence && tr.raygen_index == 0 && tr.resolved.mode == MT8NRE_SBT_RESOLVE_EXPLICIT &&
                       check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T12"),
                   "callback engine trace (DIRECT, MT8HubTraceRays regions cast): will=%d did=%d rc=%d seq=%llu, GPU scene verified",
                   bst.willCalls, bst.didCalls, bst.lastRc, (unsigned long long)bst.lastSeq);

            /* will_record decline -> ERR_ABORTED, did not called, nothing recorded. */
            MT8NRteStats sBefore, sAfter;
            mt8nr_rtengine_context_stats(te, &sBefore);
            bst.willCalls = 0; bst.didCalls = 0; bst.willRet = 1;
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            int arc = mt8nr_rtengine_record_engine_trace_on_encoder(te, (__bridge void *)enc, &call,
                cb_will, &bst, cb_did, &bst, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            mt8nr_rtengine_context_stats(te, &sAfter);
            expect(arc == MT8NRE_ERR_ABORTED && bst.willCalls == 1 && bst.didCalls == 0 &&
                       sAfter.traces_aborted_by_callback == sBefore.traces_aborted_by_callback + 1 &&
                       sAfter.traces_recorded == sBefore.traces_recorded,
                   "will_record callback veto aborts trace: rc=%d will=%d did=%d traces_recorded unchanged (%llu), aborted counter=%llu",
                   arc, bst.willCalls, bst.didCalls, (unsigned long long)sAfter.traces_recorded,
                   (unsigned long long)sAfter.traces_aborted_by_callback);

            /* Indirect engine call using MT8HubTraceRaysIndirect mirror + default INDIRECT_THREADS (flags=0). */
            MT8HubTraceRaysIndirect hubI;
            memset(&hubI, 0, sizeof(hubI));
            memcpy(hubI.regions, hub.regions, sizeof(hubI.regions));
            hubI.indirect_device_address = threadsArgsBuf.gpuAddress;
            MT8NRteEngineTraceCall icall = call;
            icall.op = MT8NRE_ENGINE_TRACE_INDIRECT;
            memcpy(&icall.regions, hubI.regions, sizeof(icall.regions));
            icall.indirect_dispatch_address = hubI.indirect_device_address;
            icall.flags = MT8NRE_TRACE_FLAG_BIND_METADATA;
            icall.width = icall.height = icall.depth = 0;
            bst.willCalls = 0; bst.didCalls = 0; bst.willRet = 0; bst.lastRc = -999; bst.lastSeq = 0;
            memset(rawOutBuf.contents, 0, rawOutBuf.length);
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            erc = mt8nr_rtengine_record_engine_trace_on_encoder(te, (__bridge void *)enc, &icall,
                cb_will, &bst, cb_did, &bst, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            src2v = erc == 0 ? te_submit_wait(te, queue, cb, NULL, "T12b-engine-indirect", NULL, NULL, NULL, NULL, err, sizeof(err)) : erc;
            expect(erc == MT8NRE_OK && src2v == MT8NRE_OK && bst.willCalls == 1 && bst.didCalls == 1 && bst.lastRc == 0 &&
                       tr.indirect == 1 && (tr.flags & MT8NRE_TRACE_RESULT_INDIRECT) != 0 && tr.threads_per_threadgroup[0] == 4 &&
                       check_scene_results((const EngineHit *)rawOutBuf.contents, NO, "T12b"),
                   "callback engine trace (INDIRECT, default threads args, MT8HubTraceRaysIndirect regions): rc=0 did=%d seq=%llu, GPU scene verified",
                   bst.didCalls, (unsigned long long)bst.lastSeq);

            /* Engine-call validation. */
            MT8NRteEngineTraceCall badCall = call;
            badCall.op = 9;
            cb = te_cb_begin(dev, sharedRS);
            enc = [cb computeCommandEncoder];
            int b1 = mt8nr_rtengine_record_engine_trace_on_encoder(te, (__bridge void *)enc, &badCall, NULL, NULL, NULL, NULL, &tr, err, sizeof(err));
            badCall = call; badCall.op = MT8NRE_ENGINE_TRACE_DIRECT; badCall.flags |= MT8NRE_TRACE_FLAG_INDIRECT_THREADS;
            int b2 = mt8nr_rtengine_record_engine_trace_on_encoder(te, (__bridge void *)enc, &badCall, NULL, NULL, NULL, NULL, &tr, err, sizeof(err));
            int b3 = mt8nr_rtengine_record_engine_trace_on_encoder(te, (__bridge void *)enc, NULL, NULL, NULL, NULL, NULL, &tr, err, sizeof(err));
            [enc endEncoding];
            [cb endCommandBuffer];
            expect(b1 == MT8NRE_ERR_INVALID && b2 == MT8NRE_ERR_INVALID && b3 == MT8NRE_ERR_INVALID,
                   "engine trace call validation: unknown op rc=%d, direct op with indirect flags rc=%d, NULL call rc=%d", b1, b2, b3);
        }

        /* ============================================================== */
        /* 320. Stats + teardown                                          */
        /* ============================================================== */
        MT8NRteStats st;
        memset(&st, 0, sizeof(st));
        mt8nr_rtengine_context_stats(te, &st);
        printf("[MT8-NATIVE-RT-ENGINE] INFO stats: pipelines(reg=%llu ext=%llu unreg=%llu repl=%llu) accels(reg=%llu repl=%llu ret=%llu fin=%llu reused=%llu) "
               "sbt(tables=%llu/%llu regions=%llu/%llu resolves=%llu rejects=%llu) traces=%llu (direct=%llu indirect=%llu engine=%llu aborted=%llu stateless=%llu defaults=%llu explicit=%llu meta=%llu) "
               "stale=%llu rejected=%llu live(p=%llu a=%llu t=%llu) retired_pending=%llu nextgens(p=%llu a=%llu)\n",
               (unsigned long long)st.pipelines_registered, (unsigned long long)st.pipelines_registered_external,
               (unsigned long long)st.pipelines_unregistered, (unsigned long long)st.pipeline_replacements,
               (unsigned long long)st.accels_registered, (unsigned long long)st.accels_replaced, (unsigned long long)st.accels_retired,
               (unsigned long long)st.accels_finalized, (unsigned long long)st.accel_tokens_reused,
               (unsigned long long)st.sbt_tables_created, (unsigned long long)st.sbt_tables_destroyed,
               (unsigned long long)st.sbt_device_regions_bound, (unsigned long long)st.sbt_device_regions_unbound,
               (unsigned long long)st.sbt_resolve_calls, (unsigned long long)st.sbt_resolve_rejects,
               (unsigned long long)st.traces_recorded, (unsigned long long)st.traces_direct, (unsigned long long)st.traces_indirect,
               (unsigned long long)st.traces_engine_call, (unsigned long long)st.traces_aborted_by_callback,
               (unsigned long long)st.trace_stateless, (unsigned long long)st.trace_region_defaults_used,
               (unsigned long long)st.trace_region_explicit_used, (unsigned long long)st.trace_metadata_writes,
               (unsigned long long)st.stale_generation_rejects, (unsigned long long)st.rejected_invalid_handles,
               (unsigned long long)st.live_pipeline_tokens, (unsigned long long)st.live_accel_tokens,
               (unsigned long long)st.live_sbt_tables, (unsigned long long)st.retired_pending,
               (unsigned long long)st.next_pipeline_generation, (unsigned long long)st.next_accel_generation);
        expect(st.pipelines_registered >= 4 && st.pipelines_registered_external >= 2 && st.pipelines_unregistered >= 2 &&
                   st.pipeline_replacements >= 1 && st.accels_registered >= 6 && st.accels_replaced >= 1 &&
                   st.accels_retired >= 2 && st.accels_finalized >= 2 && st.accel_tokens_reused >= 1,
               "token registry counters: pipelines(created=%llu external=%llu unregistered=%llu replacements=%llu) accels(registered=%llu replaced=%llu retired=%llu finalized=%llu reused=%llu)",
               (unsigned long long)st.pipelines_registered, (unsigned long long)st.pipelines_registered_external,
               (unsigned long long)st.pipelines_unregistered, (unsigned long long)st.pipeline_replacements,
               (unsigned long long)st.accels_registered, (unsigned long long)st.accels_replaced,
               (unsigned long long)st.accels_retired, (unsigned long long)st.accels_finalized, (unsigned long long)st.accel_tokens_reused);
        expect(st.sbt_tables_created == 3 && st.sbt_tables_destroyed == 1 && st.sbt_device_regions_bound >= 8 &&
                   st.sbt_resolve_calls >= 15 && st.sbt_resolve_rejects >= 8,
               "SBT counters: tables created=%llu destroyed=%llu spans bound=%llu resolve_calls=%llu resolve_rejects=%llu",
               (unsigned long long)st.sbt_tables_created, (unsigned long long)st.sbt_tables_destroyed,
               (unsigned long long)st.sbt_device_regions_bound, (unsigned long long)st.sbt_resolve_calls,
               (unsigned long long)st.sbt_resolve_rejects);
        expect(st.traces_recorded == st.traces_direct + st.traces_indirect && st.traces_recorded >= 14 &&
                   st.traces_direct >= 9 && st.traces_indirect >= 3 && st.traces_engine_call >= 2 &&
                   st.traces_aborted_by_callback == 1 && st.trace_stateless >= 1 &&
                   st.trace_region_defaults_used >= 4 && st.trace_region_explicit_used >= 2 &&
                   st.trace_metadata_writes >= 10 && st.stale_generation_rejects >= 6 &&
                   st.trace_argtable_wraps >= 10 && st.trace_external_argtables >= 1,
               "trace counters: recorded=%llu (direct=%llu indirect=%llu engine=%llu aborted=%llu) stateless=%llu defaults=%llu explicit=%llu metadata=%llu stale=%llu argtable(wrap=%llu ext=%llu)",
               (unsigned long long)st.traces_recorded, (unsigned long long)st.traces_direct, (unsigned long long)st.traces_indirect,
               (unsigned long long)st.traces_engine_call, (unsigned long long)st.traces_aborted_by_callback,
               (unsigned long long)st.trace_stateless, (unsigned long long)st.trace_region_defaults_used,
               (unsigned long long)st.trace_region_explicit_used, (unsigned long long)st.trace_metadata_writes,
               (unsigned long long)st.stale_generation_rejects, (unsigned long long)st.trace_argtable_wraps,
               (unsigned long long)st.trace_external_argtables);
        expect(st.next_pipeline_generation >= 6 && st.next_accel_generation >= 7 && st.pipeline_handle_queries >= 7,
               "generation counters: next_pipeline_generation=%llu next_accel_generation=%llu handle_queries=%llu",
               (unsigned long long)st.next_pipeline_generation, (unsigned long long)st.next_accel_generation,
               (unsigned long long)st.pipeline_handle_queries);
        /* Wrong-kind handle rejection increments rejected_invalid_handles. */
        {
            MT8NRteSbtTableInfo badinfo;
            int wrc = mt8nr_rtengine_sbt_table_info((MT8NRteSbtTable)te, &badinfo);
            MT8NRteStats st2;
            mt8nr_rtengine_context_stats(te, &st2);
            expect(wrc == MT8NRE_ERR_STATE && st2.rejected_invalid_handles >= 1,
                   "wrong-kind engine handle (ctx passed as SBT table) rejected safely rc=%d rejected_invalid_handles=%llu",
                   wrc, (unsigned long long)st2.rejected_invalid_handles);
        }

        /* ---- Teardown in dependency order ---- */
        /* 1. Function handles (7) */
        MT8RTFunctionHandle fhs[6] = { hPass, hReject, hDouble, hOffset, hMissNone, hMissAlt };
        for (int i = 0; i < 6; i++) if (fhs[i]) mt8_rt_function_handle_destroy(fhs[i]);
        /* 2. SBT tables A and B */
        if (tableA) { mt8nr_rtengine_sbt_table_destroy(tableA); tableA = NULL; }
        if (tableB) { mt8nr_rtengine_sbt_table_destroy(tableB); tableB = NULL; }
        /* 3. Unregister pipelines 0x1001, 0x1002, 0x1004 */
        int u1 = mt8nr_rtengine_unregister_pipeline(te, 0x1001, err, sizeof(err));
        int u2 = mt8nr_rtengine_unregister_pipeline(te, 0x1002, err, sizeof(err));
        int u3 = mt8nr_rtengine_unregister_pipeline(te, 0x1004, err, sizeof(err));
        expect(u1 == MT8NRE_OK && u2 == MT8NRE_OK && u3 == MT8NRE_OK, "unregister pipelines 0x1001/0x1002/0x1004 rc=%d/%d/%d", u1, u2, u3);
        /* 4. Unregister remaining accel tokens 0x2001, 0x2003, 0x2004, 0x2002(gen3) */
        uint64_t rs1 = 0, rs2 = 0, rs3 = 0, rs4 = 0;
        int a1 = mt8nr_rtengine_unregister_accel(te, 0x2001, &rs1, err, sizeof(err));
        int a2 = mt8nr_rtengine_unregister_accel(te, 0x2003, &rs2, err, sizeof(err));
        int a3 = mt8nr_rtengine_unregister_accel(te, 0x2004, &rs3, err, sizeof(err));
        int a4 = mt8nr_rtengine_unregister_accel(te, 0x2002, &rs4, err, sizeof(err));
        /* Bind zero-serial retire records in the B6 core and wait for that commit so their shared
         * residency allocations are released before context teardown. */
        uint64_t rsBind = 0;
        int bindAll = mt8nr_rtengine_note_commit(te, &rsBind, err, sizeof(err));
        int wrcAll = bindAll == MT8NRE_OK ? mt8nr_rtengine_wait_serial(te, rsBind, 20000, err, sizeof(err)) : bindAll;
        uint64_t reaped2 = 0;
        int rrcAll = mt8nr_rtengine_reap(te, &reaped2, err, sizeof(err));
        expect(a1 == MT8NRE_OK && a2 == MT8NRE_OK && a3 == MT8NRE_OK && a4 == MT8NRE_OK && bindAll == MT8NRE_OK &&
                   wrcAll == MT8NRE_OK && rrcAll == MT8NRE_OK,
               "unregister remaining accel tokens (retire sentinels %llu/%llu/%llu/%llu, bound serial %llu) + wait/reap rc=%d/%d",
               (unsigned long long)rs1, (unsigned long long)rs2, (unsigned long long)rs3, (unsigned long long)rs4,
               (unsigned long long)rsBind, wrcAll, rrcAll);
        /* 5. RT argtables + fence + library */
        if (rtArgs) mt8_rt_argtable_destroy(rtArgs);
        if (spinArgs) mt8_rt_argtable_destroy(spinArgs);
        if (plainArgs) mt8_rt_argtable_destroy(plainArgs);
        if (rtlib) mt8_rt_library_destroy(rtlib);
        rawArg = nil; rawPlainArg = nil;

        MT8NRteStats fin;
        memset(&fin, 0, sizeof(fin));
        mt8nr_rtengine_context_stats(te, &fin);
        MT8NRteContextInfo qi;
        memset(&qi, 0, sizeof(qi));
        mt8nr_rtengine_context_query(te, &qi);
        MT8RTStats rts;
        memset(&rts, 0, sizeof(rts));
        mt8_rt_context_stats(rt, &rts);
        expect(fin.live_sbt_tables == 0 && fin.live_pipeline_tokens == 0 && fin.live_accel_tokens == 0 &&
                   fin.retired_pending == 0 && fin.sbt_tables_destroyed == fin.sbt_tables_created &&
                   fin.accels_finalized == fin.accels_retired && fin.traces_recorded > 0 && fin.commits_noted >= 1 &&
                   fin.feedback_queries >= 1 && qi.live_pipeline_tokens == 0 && qi.live_accel_tokens == 0 && qi.retired_pending == 0,
               "engine teardown: live tables=%llu live pipelines=%llu live accels=%llu retired_pending=%llu finalized=%llu/%llu tables destroyed=%llu/%llu note_commits=%llu feedback=%llu",
               (unsigned long long)fin.live_sbt_tables, (unsigned long long)fin.live_pipeline_tokens,
               (unsigned long long)fin.live_accel_tokens, (unsigned long long)fin.retired_pending,
               (unsigned long long)fin.accels_finalized, (unsigned long long)fin.accels_retired,
               (unsigned long long)fin.sbt_tables_destroyed, (unsigned long long)fin.sbt_tables_created,
               (unsigned long long)fin.commits_noted, (unsigned long long)fin.feedback_queries);
        expect(rts.live_total == 0 && rts.live_accels == 0 && rts.live_pipelines == 0 && rts.live_argtables == 0 &&
                   rts.live_commands == 0 && rts.live_intersection_tables == 0 && rts.live_visible_tables == 0 &&
                   rts.live_libraries == 0 && rts.live_function_handles == 0 && rts.live_fences == 0 && rts.retired_pending == 0 &&
                   rts.retired_finalized >= 1 && rts.traces_encoded >= fin.traces_recorded,
               "underlying B6 context registry empty before context destroy: live_total=%llu accels=%llu pipelines=%llu argtables=%llu commands=%llu ift=%llu vft=%llu libs=%llu fences=%llu retired(pending=%llu finalized=%llu) rt_traces=%llu",
               (unsigned long long)rts.live_total, (unsigned long long)rts.live_accels, (unsigned long long)rts.live_pipelines,
               (unsigned long long)rts.live_argtables, (unsigned long long)rts.live_commands,
               (unsigned long long)rts.live_intersection_tables, (unsigned long long)rts.live_visible_tables,
               (unsigned long long)rts.live_libraries, (unsigned long long)rts.live_fences,
               (unsigned long long)rts.retired_pending, (unsigned long long)rts.retired_finalized,
               (unsigned long long)rts.traces_encoded);
    }
    gAllocs = nil;
    /* The checkpoint's bounded acceleration-structure recycle pool keeps retired AS resident for reuse;
     * trim drops that cache before checking that the shared residency set is drained. */
    uint64_t trimmedBytes = 0;
    int trimrc = mt8_rt_context_trim(rt, &trimmedBytes);
    expect(trimrc == MT8_RT_OK, "trim acceleration-structure recycle cache rc=%d freed=%llu bytes",
           trimrc, (unsigned long long)trimmedBytes);
    /* Remove caller buffers from the shared residency set before counting. */
    for (id<MTLBuffer> b in gResident) mt8_rt_context_remove_resident_buffer(rt, (__bridge void *)b, NULL, 0);
    NSUInteger allocationsBeforeCtxDestroy = sharedRS.allocationCount;
    expect(allocationsBeforeCtxDestroy == 0, "shared residency set drained by teardown (allocationCount=%lu)", (unsigned long)allocationsBeforeCtxDestroy);
    mt8nr_rtengine_context_destroy(te);
    gResident = nil;
    expect(sharedRS.allocationCount == 0, "engine context destroyed; shared residency allocationCount=%lu", (unsigned long)sharedRS.allocationCount);
    (void)te_commit_note;
    (void)check_scene_results;

    if (gFails == 0) printf("selftest PASS checks=%d\n", gChecks);
    else printf("selftest FAIL checks=%d fails=%d\n", gChecks, gFails);
    return gFails == 0 ? 0 : 1;
}

int main(void) {
    @autoreleasepool {
        return run_selftest();
    }
}
