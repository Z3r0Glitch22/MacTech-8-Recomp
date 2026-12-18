// MT8 native Metal 4 hardware ray tracing & acceleration-structure selftest (V14A167 B6).
// Builds a triangle BLAS + single-instance TLAS on the GPU with MTL4 command recording,
// compiles a native ray-tracing pipeline from runtime MSL (ray-generation kernel + linked
// intersection/callable functions), traces hit/miss rays, validates exact results, and
// exercises size queries, refit, copy/copy-and-compact, GPU-driven instance count /
// indirect dispatch, completion feedback, timestamps, residency and retire lifetime.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../../runtime/native/renderer/MT8NativeRT.h"

static int gChecks = 0;
static int gFails = 0;

static int expect(BOOL cond, const char *fmt, ...) {
    char buf[1200];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (cond) {
        printf("[MT8-NATIVE-RT] PASS %s\n", buf);
        gChecks++;
        return 1;
    }
    printf("[MT8-NATIVE-RT] FAIL %s\n", buf);
    gFails++;
    gChecks++;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Runtime MSL: ray-generation kernels + procedural/callable shader groups.   */
/* Metal fuses ray generation, miss handling and closest-hit shading into the */
/* trace compute kernel; [[intersection(...)]] and [[visible]] functions are  */
/* linked into the pipeline and addressed through function tables.            */
/* ------------------------------------------------------------------------- */
static const char *kRTMSL =
"#include <metal_stdlib>\n"
"#include <metal_raytracing>\n"
"using namespace metal;\n"
"using namespace metal::raytracing;\n"
"\n"
"struct RayDesc {\n"
"    packed_float3 origin; float min_distance;\n"
"    packed_float3 direction; float max_distance;\n"
"};\n"
"struct HitOut {\n"
"    uint type; uint primitive_id; uint geometry_id; uint instance_id;\n"
"    float distance; float bary_x; float bary_y; float callable_value;\n"
"    uint front_facing; uint user_instance_id; uint pad0; uint pad1;\n"
"};\n"
"static inline uint hit_type_code(intersection_type t) {\n"
"    if (t == intersection_type::triangle) return 1u;\n"
"    if (t == intersection_type::bounding_box) return 2u;\n"
"    return 0u;\n"
"}\n"
"\n"
"kernel void rt_trace_opaque(instance_acceleration_structure scene [[buffer(0)]],\n"
"                            const device RayDesc *rays [[buffer(1)]],\n"
"                            device HitOut *out [[buffer(2)]],\n"
"                            constant uint &ray_count [[buffer(3)]],\n"
"                            uint tid [[thread_position_in_grid]])\n"
"{\n"
"    if (tid >= ray_count) return;\n"
"    ray r(float3(rays[tid].origin), float3(rays[tid].direction), rays[tid].min_distance, rays[tid].max_distance);\n"
"    intersector<triangle_data, instancing> isect;\n"
"    auto res = isect.intersect(r, scene);\n"
"    HitOut o;\n"
"    o.type = hit_type_code((intersection_type)res.type);\n"
"    o.primitive_id = res.primitive_id;\n"
"    o.geometry_id = res.geometry_id;\n"
"    o.instance_id = res.instance_id;\n"
"    o.distance = res.distance;\n"
"    o.bary_x = res.triangle_barycentric_coord.x;\n"
"    o.bary_y = res.triangle_barycentric_coord.y;\n"
"    o.callable_value = 0.0f;\n"
"    o.front_facing = res.triangle_front_facing ? 1u : 0u;\n"
"    o.user_instance_id = res.user_instance_id;\n"
"    o.pad0 = 0; o.pad1 = 0;\n"
"    out[tid] = o;\n"
"}\n"
"\n"
"struct BoxResult {\n"
"    bool accept [[accept_intersection]];\n"
"    float distance [[distance]];\n"
"};\n"
"\n"
"[[intersection(bounding_box, instancing)]]\n"
"BoxResult box_procedural(float3 origin [[origin]], float3 direction [[direction]],\n"
"                         float min_distance [[min_distance]], float max_distance [[max_distance]],\n"
"                         uint primitive_id [[primitive_id]], uint geometry_id [[geometry_id]],\n"
"                         uint instance_id [[instance_id]])\n"
"{\n"
"    BoxResult r;\n"
"    r.accept = true;\n"
"    r.distance = 0.25f;\n"
"    return r;\n"
"}\n"
"\n"
"[[intersection(triangle, triangle_data, instancing)]]\n"
"bool tri_reject(uint primitive_id [[primitive_id]], uint geometry_id [[geometry_id]],\n"
"                float2 bary [[barycentric_coord]], bool front_facing [[front_facing]],\n"
"                uint instance_id [[instance_id]])\n"
"{\n"
"    return false;\n"
"}\n"
"\n"
"[[intersection(triangle, triangle_data, instancing)]]\n"
"bool tri_accept(uint primitive_id [[primitive_id]], uint geometry_id [[geometry_id]],\n"
"                float2 bary [[barycentric_coord]], bool front_facing [[front_facing]],\n"
"                uint instance_id [[instance_id]])\n"
"{\n"
"    return true;\n"
"}\n"
"\n"
"[[visible]] float callable_double(float x) { return x * 2.0f; }\n"
"[[visible]] float callable_offset(float x) { return x + 10.0f; }\n"
"\n"
"kernel void rt_trace_procedural(instance_acceleration_structure scene [[buffer(0)]],\n"
"                                intersection_function_table<triangle_data, instancing> ift [[buffer(1)]],\n"
"                                visible_function_table<float(float)> callables [[buffer(2)]],\n"
"                                const device RayDesc *rays [[buffer(3)]],\n"
"                                device HitOut *out [[buffer(4)]],\n"
"                                constant uint &ray_count [[buffer(5)]],\n"
"                                uint tid [[thread_position_in_grid]])\n"
"{\n"
"    if (tid >= ray_count) return;\n"
"    ray r(float3(rays[tid].origin), float3(rays[tid].direction), rays[tid].min_distance, rays[tid].max_distance);\n"
"    intersector<triangle_data, instancing> isect;\n"
"    auto res = isect.intersect(r, scene, ift);\n"
"    HitOut o;\n"
"    o.type = hit_type_code((intersection_type)res.type);\n"
"    o.primitive_id = res.primitive_id;\n"
"    o.geometry_id = res.geometry_id;\n"
"    o.instance_id = res.instance_id;\n"
"    o.distance = res.distance;\n"
"    o.bary_x = res.triangle_barycentric_coord.x;\n"
"    o.bary_y = res.triangle_barycentric_coord.y;\n"
"    o.callable_value = callables[tid % 2](3.0f);\n"
"    o.front_facing = res.triangle_front_facing ? 1u : 0u;\n"
"    o.user_instance_id = res.user_instance_id;\n"
"    o.pad0 = 0; o.pad1 = 0;\n"
"    out[tid] = o;\n"
"}\n";

typedef struct { float x, y, z; } V3;
typedef struct { V3 origin; float min_dist; V3 direction; float max_dist; } RayDesc;
typedef struct {
    uint32_t type; uint32_t primitive_id; uint32_t geometry_id; uint32_t instance_id;
    float distance; float bary_x; float bary_y; float callable_value;
    uint32_t front_facing; uint32_t user_instance_id; uint32_t pad0; uint32_t pad1;
} HitOut;

enum { HIT_NONE = 0, HIT_TRIANGLE = 1, HIT_BOUNDING_BOX = 2 };

static id<MTLBuffer> make_shared(id<MTLDevice> dev, const void *bytes, NSUInteger len) {
    if (bytes) return [dev newBufferWithBytes:bytes length:len options:MTLResourceStorageModeShared];
    return [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
}

static BOOL nearf(float v, float e, float tol) { return isfinite(v) && fabsf(v - e) <= tol; }

static int run_selftest(void) {
    char err[1024];
    err[0] = 0;
    int rc = 0;

    /* ------------------------------------------------------------------ */
    /* 1. Standalone context / device attachment                           */
    /* ------------------------------------------------------------------ */
    MT8RTContext ctx = NULL;
    rc = mt8_rt_context_create_standalone(&ctx, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && ctx != NULL, "context create standalone (rc=%d%s%s)", rc, rc ? " err=" : "", rc ? err : ""))
        return 1;
    MT8RTContextInfo cinfo;
    rc = mt8_rt_context_query(ctx, &cinfo);
    expect(rc == MT8_RT_OK && cinfo.supports_raytracing == 1 && cinfo.supports_metal4 == 1 && cinfo.owns_queue == 1 && cinfo.owns_residency == 1,
           "context query: device='%s' raytracing=%u metal4=%u rt-from-render=%u ts_hz=%llu own_queue=%u own_residency=%u",
           cinfo.device_name, cinfo.supports_raytracing, cinfo.supports_metal4, cinfo.supports_raytracing_from_render,
           (unsigned long long)cinfo.timestamp_frequency_hz, cinfo.owns_queue, cinfo.owns_residency);
    expect(cinfo.device_name[0] != 0 && cinfo.timestamp_frequency_hz > 0 && cinfo.recommended_max_working_set_size > 0,
           "device identity/recommended working set = %llu bytes, timestamp frequency = %llu Hz (period %.4f ns)",
           (unsigned long long)cinfo.recommended_max_working_set_size, (unsigned long long)cinfo.timestamp_frequency_hz,
           mt8_rt_context_timestamp_period_ns(ctx));
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mt8_rt_context_mtl_device(ctx);
    id<MTL4CommandQueue> rtQueue = (__bridge id<MTL4CommandQueue>)mt8_rt_context_mtl4_queue(ctx);
    expect(dev != nil && rtQueue != nil, "context exposes bridged MTLDevice=%p MTL4CommandQueue=%p", dev, rtQueue);

    /* ------------------------------------------------------------------ */
    /* 2. Shader library + linked functions/tables descriptors             */
    /* ------------------------------------------------------------------ */
    MT8RTLibrary lib = NULL;
    rc = mt8_rt_library_from_source(ctx, kRTMSL, "selftest-rt-msl", &lib, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && lib != NULL, "runtime MSL library compile via MTL4Compiler (functions=%u%s%s)",
                mt8_rt_library_function_count(lib), rc ? " err=" : "", rc ? err : ""))
        return 1;

    /* Buffers: geometry */
    V3 verts[6] = {
        {-1, -1, 0}, {1, -1, 0}, {0, 1, 0},   /* geometry 0 of opaque BLAS: near triangle at z=0 */
        {4, -1, 4}, {6, -1, 4}, {5, 1, 4},    /* geometry 1 of opaque BLAS: far triangle at z=4, x in [4,6] */
    };
    V3 verts2[6];
    memcpy(verts2, verts, sizeof(verts2));
    verts2[0].z = 1; verts2[1].z = 1; verts2[2].z = 1; /* refit_with_desc source: near triangle at z=1 */
    uint32_t indices[6] = {0, 1, 2, 3, 4, 5};
    V3 procVerts[6] = {
        {-1, -1, 0}, {1, -1, 0}, {0, 1, 0},
        {-1, -1, 2}, {1, -1, 2}, {0, 1, 2},
    };
    float boxData[6] = {4.5f, -0.5f, -0.5f, 5.5f, 0.5f, 0.5f};

    id<MTLBuffer> vb = make_shared(dev, verts, sizeof(verts));
    id<MTLBuffer> vb2 = make_shared(dev, verts2, sizeof(verts2));
    id<MTLBuffer> ib = make_shared(dev, indices, sizeof(indices));
    id<MTLBuffer> procVb = make_shared(dev, procVerts, sizeof(procVerts));
    id<MTLBuffer> boxBuf = make_shared(dev, boxData, sizeof(boxData));

    RayDesc raysOpaque[5] = {
        {{0, 0, -1}, 0.001f, {0, 0, 1}, 100.0f},  /* ray 0: hits opaque geom0 at z=0 -> t=1 */
        {{0, 0, -1}, 0.001f, {0, 1, 0}, 100.0f},  /* ray 1: parallel miss */
        {{5, 0, -1}, 0.001f, {0, 0, 1}, 100.0f},  /* ray 2: hits opaque geom1 at z=4 -> t=5 */
        {{9, 9, -1}, 0.001f, {0, 0, 1}, 100.0f},  /* ray 3: miss */
        {{5, 0, 5}, 0.001f, {0, 0, -1}, 100.0f},  /* ray 4: hits geom1 from behind at z=4 -> t=1 */
    };
    RayDesc raysBox[2] = {
        {{5, 0, -1}, 0.001f, {0, 0, 1}, 100.0f},  /* ray 0: inside bbox xy footprint -> box_procedural t=0.25 */
        {{0, 0, -1}, 0.001f, {0, 0, 1}, 100.0f},  /* ray 1: outside bbox -> miss */
    };
    RayDesc raysTri[2] = {
        {{0, 0, -1}, 0.001f, {0, 0, 1}, 100.0f},  /* ray 0: near tri rejected by IFT[0], far tri accepted by IFT[1] -> t=3 */
        {{0, 0, -1}, 0.001f, {0, 1, 0}, 100.0f},  /* ray 1: miss */
    };
    id<MTLBuffer> rayOpaqueBuf = make_shared(dev, raysOpaque, sizeof(raysOpaque));
    id<MTLBuffer> rayBoxBuf = make_shared(dev, raysBox, sizeof(raysBox));
    id<MTLBuffer> rayTriBuf = make_shared(dev, raysTri, sizeof(raysTri));
    id<MTLBuffer> outOpaqueBuf = make_shared(dev, NULL, sizeof(HitOut) * 5);
    id<MTLBuffer> outProcBuf = make_shared(dev, NULL, sizeof(HitOut) * 2);
    id<MTLBuffer> outTriProcBuf = make_shared(dev, NULL, sizeof(HitOut) * 2);
    uint32_t count5 = 5, count2 = 2;
    id<MTLBuffer> countOpaqueBuf = make_shared(dev, &count5, sizeof(count5));
    id<MTLBuffer> countProcBuf = make_shared(dev, &count2, sizeof(count2));
    id<MTLBuffer> sizeBuf = make_shared(dev, NULL, 64);
    id<MTLBuffer> dispBuf = make_shared(dev, NULL, 64);
    id<MTLBuffer> countIndBuf = make_shared(dev, NULL, 16);
    id<MTLBuffer> instOpaqueBuf = make_shared(dev, NULL, 256);
    id<MTLBuffer> instBoxBuf = make_shared(dev, NULL, 256);
    id<MTLBuffer> instTriBuf = make_shared(dev, NULL, 256);
    id<MTLBuffer> instIndBuf = make_shared(dev, NULL, 256);
    id<MTLBuffer> instRetireBuf = make_shared(dev, NULL, 256);

    /* Metal 4 resources are untracked: caller-owned buffers must be made resident
     * through the context's MTLResidencySet before GPU commands read/write them. */
    {
        NSArray<id<MTLBuffer>> *residentBuffers = @[ vb, vb2, ib, procVb, boxBuf, rayOpaqueBuf, rayBoxBuf, rayTriBuf,
                                                     outOpaqueBuf, outProcBuf, outTriProcBuf, countOpaqueBuf, countProcBuf,
                                                     sizeBuf, dispBuf, countIndBuf, instOpaqueBuf, instBoxBuf, instTriBuf,
                                                     instIndBuf, instRetireBuf ];
        int rrc = MT8_RT_OK;
        for (id<MTLBuffer> rb in residentBuffers) {
            rrc = mt8_rt_context_add_resident_buffer(ctx, (__bridge void *)rb, err, sizeof(err));
            if (rrc != MT8_RT_OK) break;
        }
        if (!expect(rrc == MT8_RT_OK, "registered %lu caller buffers in context residency set (addAllocation + commit)%s",
                    (unsigned long)residentBuffers.count, rrc ? err : ""))
            return 1;
    }

    /* ------------------------------------------------------------------ */
    /* 3. BLAS/TLAS descriptors, native size queries, accel creation       */
    /* ------------------------------------------------------------------ */
    MT8RTTriangleGeometryDesc opaqueTris[2];
    memset(opaqueTris, 0, sizeof(opaqueTris));
    opaqueTris[0].struct_size = sizeof(MT8RTTriangleGeometryDesc);
    opaqueTris[0].flags = MT8_RT_GEOM_FLAG_OPAQUE;
    opaqueTris[0].vertex_format = MT8_RT_VERTEX_FLOAT3;
    opaqueTris[0].vertex_stride = sizeof(V3);
    opaqueTris[0].index_type = MT8_RT_INDEX_UINT32;
    opaqueTris[0].triangle_count = 1;
    opaqueTris[0].vertex_buffer_address = vb.gpuAddress;
    opaqueTris[0].vertex_buffer_length = vb.length;
    opaqueTris[0].index_buffer_address = ib.gpuAddress;
    opaqueTris[0].index_buffer_length = ib.length;
    opaqueTris[0].label = "near-triangle";
    opaqueTris[1] = opaqueTris[0];
    opaqueTris[1].index_buffer_address = ib.gpuAddress + 3 * sizeof(uint32_t);
    opaqueTris[1].index_buffer_length = 12;
    opaqueTris[1].label = "far-triangle";

    MT8RTBLASDesc blasOpaqueDesc;
    memset(&blasOpaqueDesc, 0, sizeof(blasOpaqueDesc));
    blasOpaqueDesc.struct_size = sizeof(blasOpaqueDesc);
    blasOpaqueDesc.flags = MT8_RT_ACCEL_USAGE_REFIT;
    blasOpaqueDesc.geometry_count = 2;
    blasOpaqueDesc.triangles = opaqueTris;
    blasOpaqueDesc.label = "blas-opaque-2geom";

    MT8RTBoundingBoxGeometryDesc bboxGeom;
    memset(&bboxGeom, 0, sizeof(bboxGeom));
    bboxGeom.struct_size = sizeof(bboxGeom);
    bboxGeom.bounding_box_count = 1;
    bboxGeom.bounding_box_stride = 24;
    bboxGeom.bounding_box_buffer_address = boxBuf.gpuAddress;
    bboxGeom.bounding_box_buffer_length = boxBuf.length;
    bboxGeom.label = "procedural-box";
    MT8RTBLASDesc blasBBoxDesc;
    memset(&blasBBoxDesc, 0, sizeof(blasBBoxDesc));
    blasBBoxDesc.struct_size = sizeof(blasBBoxDesc);
    blasBBoxDesc.geometry_count = 1;
    blasBBoxDesc.bounding_boxes = &bboxGeom;
    blasBBoxDesc.label = "blas-procedural-bbox";

    MT8RTTriangleGeometryDesc procTris[2];
    memset(procTris, 0, sizeof(procTris));
    procTris[0].struct_size = sizeof(MT8RTTriangleGeometryDesc);
    procTris[0].flags = MT8_RT_GEOM_FLAG_NONE; /* non-opaque: invokes intersection function */
    procTris[0].intersection_function_table_offset = 0;
    procTris[0].vertex_format = MT8_RT_VERTEX_FLOAT3;
    procTris[0].vertex_stride = sizeof(V3);
    procTris[0].index_type = MT8_RT_INDEX_UINT32;
    procTris[0].triangle_count = 1;
    procTris[0].vertex_buffer_address = procVb.gpuAddress;
    procTris[0].vertex_buffer_length = procVb.length;
    procTris[0].index_buffer_address = ib.gpuAddress;
    procTris[0].index_buffer_length = ib.length;
    procTris[0].label = "nonopaque-near";
    procTris[1] = procTris[0];
    procTris[1].intersection_function_table_offset = 1;
    procTris[1].index_buffer_address = ib.gpuAddress + 3 * sizeof(uint32_t);
    procTris[1].index_buffer_length = 12;
    procTris[1].label = "nonopaque-far";
    MT8RTBLASDesc blasProcDesc;
    memset(&blasProcDesc, 0, sizeof(blasProcDesc));
    blasProcDesc.struct_size = sizeof(blasProcDesc);
    blasProcDesc.geometry_count = 2;
    blasProcDesc.triangles = procTris;
    blasProcDesc.label = "blas-procedural-triangles";

    MT8RTBuildSizes sOpaque = {0, 0, 0}, sBBox = {0, 0, 0}, sProc = {0, 0, 0}, sTlas = {0, 0, 0};
    rc = mt8_rt_blas_sizes(ctx, &blasOpaqueDesc, &sOpaque, err, sizeof(err));
    expect(rc == MT8_RT_OK && sOpaque.acceleration_structure_size > 0 && sOpaque.build_scratch_size > 0,
           "BLAS size query (2 triangle geoms): as=%llu build_scratch=%llu refit_scratch=%llu",
           (unsigned long long)sOpaque.acceleration_structure_size, (unsigned long long)sOpaque.build_scratch_size,
           (unsigned long long)sOpaque.refit_scratch_size);
    rc = mt8_rt_blas_sizes(ctx, &blasBBoxDesc, &sBBox, err, sizeof(err));
    expect(rc == MT8_RT_OK && sBBox.acceleration_structure_size > 0 && sBBox.build_scratch_size > 0,
           "BLAS size query (bounding-box procedural geom): as=%llu build_scratch=%llu",
           (unsigned long long)sBBox.acceleration_structure_size, (unsigned long long)sBBox.build_scratch_size);
    rc = mt8_rt_blas_sizes(ctx, &blasProcDesc, &sProc, err, sizeof(err));
    expect(rc == MT8_RT_OK && sProc.acceleration_structure_size > 0 && sProc.build_scratch_size > 0,
           "BLAS size query (2 non-opaque triangle geoms with IFT offsets): as=%llu build_scratch=%llu",
           (unsigned long long)sProc.acceleration_structure_size, (unsigned long long)sProc.build_scratch_size);

    /* Negative descriptor validation: heterogeneous geometry array is rejected (not mixed). */
    {
        MT8RTBLASDesc bad;
        memset(&bad, 0, sizeof(bad));
        bad.geometry_count = 1;
        char berr[256]; berr[0] = 0;
        int brc = mt8_rt_blas_sizes(ctx, &bad, &sProc, berr, sizeof(berr));
        expect(brc != MT8_RT_OK && berr[0] != 0, "BLAS descriptor validation rejects missing geometry array (rc=%d, '%s')", brc, berr);
    }

    MT8RTAccel blasOpaque = NULL, blasBBox = NULL, blasProc = NULL, tlasMain = NULL, tlasProc = NULL, tlasTriProc = NULL;
    rc = mt8_rt_blas_create(ctx, &blasOpaqueDesc, 0, &blasOpaque, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && blasOpaque && mt8_rt_accel_kind(blasOpaque) == MT8_RT_ACCEL_KIND_BLAS, "BLAS create (opaque 2-geometry, usage refit) size=%llu res_id=%llu%s%s",
                (unsigned long long)mt8_rt_accel_size(blasOpaque), (unsigned long long)mt8_rt_accel_gpu_resource_id(blasOpaque),
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_blas_create(ctx, &blasBBoxDesc, 0, &blasBBox, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && blasBBox, "BLAS create (bounding-box geometry) size=%llu res_id=%llu%s%s",
                (unsigned long long)mt8_rt_accel_size(blasBBox), (unsigned long long)mt8_rt_accel_gpu_resource_id(blasBBox),
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_blas_create(ctx, &blasProcDesc, 0, &blasProc, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && blasProc, "BLAS create (non-opaque triangle geoms) size=%llu res_id=%llu%s%s",
                (unsigned long long)mt8_rt_accel_size(blasProc), (unsigned long long)mt8_rt_accel_gpu_resource_id(blasProc),
                rc ? " err=" : "", rc ? err : ""))
        return 1;

    /* Instances: Metal 4 indirect instance descriptors reference BLAS by gpuResourceID. */
    MT8RTInstanceIndirect inst;
    MT8RTInstanceIndirectDesc idesc;
    memset(&idesc, 0, sizeof(idesc));
    idesc.struct_size = sizeof(idesc);
    idesc.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING | MT8_RT_INSTANCE_OPTION_OPAQUE;
    idesc.mask = 0xFF;
    idesc.user_id = 7;
    idesc.acceleration_structure_id = mt8_rt_accel_gpu_resource_id(blasOpaque);
    mt8_rt_instance_indirect_init(&inst, &idesc);
    memcpy(instOpaqueBuf.contents, &inst, sizeof(inst));
    expect(mt8_rt_instance_indirect_stride() == 72 && sizeof(MT8RTInstanceIndirect) == 72 && inst.transform_column_major_4x3[0] == 1.0f && inst.transform_column_major_4x3[4] == 1.0f && inst.transform_column_major_4x3[8] == 1.0f && inst.transform_column_major_4x3[9] == 0.0f && inst.transform_column_major_4x3[10] == 0.0f && inst.transform_column_major_4x3[11] == 0.0f,
           "indirect instance descriptor init: stride=%u identity-transform user_id=%u mask=0x%x res_id=%llu",
           mt8_rt_instance_indirect_stride(), inst.user_id, inst.mask, (unsigned long long)inst.acceleration_structure_id);

    memset(&idesc, 0, sizeof(idesc));
    idesc.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING;
    idesc.mask = 0xFF;
    idesc.user_id = 11;
    idesc.acceleration_structure_id = mt8_rt_accel_gpu_resource_id(blasBBox);
    mt8_rt_instance_indirect_init(&inst, &idesc);
    memcpy(instBoxBuf.contents, &inst, sizeof(inst));

    memset(&idesc, 0, sizeof(idesc));
    idesc.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING;
    idesc.mask = 0xFF;
    idesc.user_id = 21;
    idesc.acceleration_structure_id = mt8_rt_accel_gpu_resource_id(blasProc);
    mt8_rt_instance_indirect_init(&inst, &idesc);
    memcpy(instTriBuf.contents, &inst, sizeof(inst));

    MT8RTLASDesc tlasMainDesc;
    memset(&tlasMainDesc, 0, sizeof(tlasMainDesc));
    tlasMainDesc.struct_size = sizeof(tlasMainDesc);
    tlasMainDesc.flags = MT8_RT_ACCEL_USAGE_REFIT;
    tlasMainDesc.instance_descriptor_type = MT8_RT_INSTANCE_INDIRECT;
    tlasMainDesc.instance_count = 1;
    tlasMainDesc.instance_descriptor_address = instOpaqueBuf.gpuAddress;
    tlasMainDesc.instance_descriptor_length = sizeof(MT8RTInstanceIndirect);
    tlasMainDesc.instance_descriptor_stride = sizeof(MT8RTInstanceIndirect);
    tlasMainDesc.matrix_layout = MT8_RT_MATRIX_COLUMN_MAJOR;
    tlasMainDesc.label = "tlas-main";

    MT8RTLASDesc tlasBoxDesc = tlasMainDesc;
    tlasBoxDesc.flags = 0;
    tlasBoxDesc.instance_descriptor_address = instBoxBuf.gpuAddress;
    tlasBoxDesc.label = "tlas-procedural-box";

    MT8RTLASDesc tlasTriDesc = tlasMainDesc;
    tlasTriDesc.flags = 0;
    tlasTriDesc.instance_descriptor_address = instTriBuf.gpuAddress;
    tlasTriDesc.label = "tlas-procedural-tri";

    rc = mt8_rt_tlas_sizes(ctx, &tlasMainDesc, &sTlas, err, sizeof(err));
    expect(rc == MT8_RT_OK && sTlas.acceleration_structure_size > 0 && sTlas.build_scratch_size > 0,
           "TLAS size query (single indirect instance): as=%llu build_scratch=%llu refit_scratch=%llu",
           (unsigned long long)sTlas.acceleration_structure_size, (unsigned long long)sTlas.build_scratch_size,
           (unsigned long long)sTlas.refit_scratch_size);

    rc = mt8_rt_tlas_create(ctx, &tlasMainDesc, 0, &tlasMain, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && tlasMain && mt8_rt_accel_kind(tlasMain) == MT8_RT_ACCEL_KIND_TLAS, "TLAS create (single-instance main) size=%llu res_id=%llu%s%s",
                (unsigned long long)mt8_rt_accel_size(tlasMain), (unsigned long long)mt8_rt_accel_gpu_resource_id(tlasMain),
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_tlas_create(ctx, &tlasBoxDesc, 0, &tlasProc, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && tlasProc, "TLAS create (procedural box instance)%s%s", rc ? " err=" : "", rc ? err : "")) return 1;
    rc = mt8_rt_tlas_create(ctx, &tlasTriDesc, 0, &tlasTriProc, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && tlasTriProc, "TLAS create (non-opaque triangle instance)%s%s", rc ? " err=" : "", rc ? err : "")) return 1;

    /* ------------------------------------------------------------------ */
    /* 4. Pipelines (MTL4 native static linking + dynamic linking path)    */
    /* ------------------------------------------------------------------ */
    MT8RTPipeline pipeOpaque = NULL, pipeProc = NULL, pipeLegacy = NULL;
    MT8RTPipelineDesc pd;
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.library = lib;
    pd.kernel_name = "rt_trace_opaque";
    pd.max_recursion_depth = 1;
    pd.max_triangle_stack_depth = 16;
    pd.max_instance_stack_depth = 4;
    pd.payload_size = 16;
    pd.attribute_size = 8;
    pd.label = "rt-opaque";
    rc = mt8_rt_pipeline_create(ctx, &pd, &pipeOpaque, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && pipeOpaque, "ray-tracing pipeline create (MTL4 static-linking path, kernel rt_trace_opaque)%s%s",
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    MT8RTPipelineInfo pinfo;
    memset(&pinfo, 0, sizeof(pinfo));
    mt8_rt_pipeline_info(pipeOpaque, &pinfo);
    expect(pinfo.max_total_threads_per_threadgroup > 0 && pinfo.thread_execution_width > 0 && pinfo.legacy_linking == 0 &&
               pinfo.linked_kernel_count == 1 && pinfo.payload_size == 16 && pinfo.max_triangle_stack_depth == 16,
           "pipeline info (opaque): maxThreads=%u execWidth=%u legacy=%u dynamic=%u linked(k=%u i=%u c=%u) metadata(rec=%u tri=%u inst=%u payload=%u attr=%u)",
           pinfo.max_total_threads_per_threadgroup, pinfo.thread_execution_width, pinfo.legacy_linking, pinfo.dynamic_linking,
           pinfo.linked_kernel_count, pinfo.linked_intersection_count, pinfo.linked_callable_count,
           pinfo.max_recursion_depth, pinfo.max_triangle_stack_depth, pinfo.max_instance_stack_depth, pinfo.payload_size, pinfo.attribute_size);

    const char *ifn_names[3] = {"box_procedural", "tri_reject", "tri_accept"};
    const char *call_names[2] = {"callable_double", "callable_offset"};
    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.library = lib;
    pd.kernel_name = "rt_trace_procedural";
    pd.intersection_function_names = ifn_names;
    pd.intersection_function_count = 3;
    pd.callable_function_names = call_names;
    pd.callable_function_count = 2;
    pd.max_call_stack_depth = 16; /* exercises MTL4PipelineStageDynamicLinkingDescriptor path */
    pd.label = "rt-procedural";
    rc = mt8_rt_pipeline_create(ctx, &pd, &pipeProc, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && pipeProc, "ray-tracing pipeline create (linked 3 intersection + 2 callable functions, dynamic linking depth=16)%s%s",
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    memset(&pinfo, 0, sizeof(pinfo));
    mt8_rt_pipeline_info(pipeProc, &pinfo);
    expect(pinfo.linked_intersection_count == 3 && pinfo.linked_callable_count == 2 && pinfo.dynamic_linking == 1 &&
               mt8_rt_pipeline_linked_function_count(pipeProc) == 6,
           "pipeline info (procedural): linked total=%u (kernel=%u intersection=%u callable=%u) dynamic_linking=%u maxCallStackDepth=%u",
           mt8_rt_pipeline_linked_function_count(pipeProc), pinfo.linked_kernel_count, pinfo.linked_intersection_count,
           pinfo.linked_callable_count, pinfo.dynamic_linking, pinfo.max_call_stack_depth);
    {
        char lname[64]; uint32_t lkind = 0;
        BOOL ok = YES; int seen[6] = {0, 0, 0, 0, 0, 0};
        for (uint32_t i = 0; i < mt8_rt_pipeline_linked_function_count(pipeProc); i++) {
            memset(lname, 0, sizeof(lname));
            if (mt8_rt_pipeline_linked_function_info(pipeProc, i, lname, sizeof(lname), &lkind) != MT8_RT_OK || !lname[0]) { ok = NO; break; }
            if (strcmp(lname, "rt_trace_procedural") == 0 && lkind == MT8_RT_FN_KIND_KERNEL) seen[0]++;
            if (strcmp(lname, "box_procedural") == 0 && lkind == MT8_RT_FN_KIND_INTERSECTION) seen[1]++;
            if (strcmp(lname, "tri_reject") == 0 && lkind == MT8_RT_FN_KIND_INTERSECTION) seen[2]++;
            if (strcmp(lname, "tri_accept") == 0 && lkind == MT8_RT_FN_KIND_INTERSECTION) seen[3]++;
            if (strcmp(lname, "callable_double") == 0 && lkind == MT8_RT_FN_KIND_CALLABLE) seen[4]++;
            if (strcmp(lname, "callable_offset") == 0 && lkind == MT8_RT_FN_KIND_CALLABLE) seen[5]++;
        }
        expect(ok && seen[0] && seen[1] && seen[2] && seen[3] && seen[4] && seen[5],
               "pipeline linked-function enumeration reports kernel, 3 intersection groups and 2 callable groups");
    }

    memset(&pd, 0, sizeof(pd));
    pd.struct_size = sizeof(pd);
    pd.flags = MT8_RT_PIPELINE_FLAG_LEGACY_LINKING;
    pd.library = lib;
    pd.kernel_name = "rt_trace_opaque";
    pd.label = "rt-opaque-legacy-fallback";
    rc = mt8_rt_pipeline_create(ctx, &pd, &pipeLegacy, err, sizeof(err));
    expect(rc == MT8_RT_OK && pipeLegacy, "ray-tracing pipeline create (legacy linkedFunctions fallback path)%s%s",
           rc ? " err=" : "", rc ? err : "");
    if (pipeLegacy) {
        memset(&pinfo, 0, sizeof(pinfo));
        mt8_rt_pipeline_info(pipeLegacy, &pinfo);
        expect(pinfo.legacy_linking == 1, "legacy fallback pipeline reports legacy_linking=1");
    }

    /* ------------------------------------------------------------------ */
    /* 5. Shader-group handle queries + function tables + argument tables  */
    /* ------------------------------------------------------------------ */
    MT8RTFunctionHandle hBox = NULL, hReject = NULL, hAccept = NULL, hCallDouble = NULL, hCallOffset = NULL;
    rc = mt8_rt_pipeline_get_function_handle(pipeProc, "box_procedural", &hBox, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && hBox && mt8_rt_function_handle_kind(hBox) == MT8_RT_HANDLE_KIND_INTERSECTION, "shader-group handle query 'box_procedural' (intersection)%s%s",
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_pipeline_get_function_handle(pipeProc, "tri_reject", &hReject, err, sizeof(err));
    rc |= mt8_rt_pipeline_get_function_handle(pipeProc, "tri_accept", &hAccept, err, sizeof(err));
    rc |= mt8_rt_pipeline_get_function_handle(pipeProc, "callable_double", &hCallDouble, err, sizeof(err));
    rc |= mt8_rt_pipeline_get_function_handle(pipeProc, "callable_offset", &hCallOffset, err, sizeof(err));
    {
        char hname[64] = {0};
        mt8_rt_function_handle_name(hCallDouble, hname, sizeof(hname));
        expect(rc == MT8_RT_OK && hReject && hAccept && hCallDouble && hCallOffset &&
                   mt8_rt_function_handle_kind(hReject) == MT8_RT_HANDLE_KIND_INTERSECTION &&
                   mt8_rt_function_handle_kind(hAccept) == MT8_RT_HANDLE_KIND_INTERSECTION &&
                   mt8_rt_function_handle_kind(hCallDouble) == MT8_RT_HANDLE_KIND_VISIBLE &&
                   mt8_rt_function_handle_kind(hCallOffset) == MT8_RT_HANDLE_KIND_VISIBLE &&
                   strcmp(hname, "callable_double") == 0,
               "shader-group handles: tri_reject/tri_accept=intersection, callable_double('%s')/callable_offset=visible, gpu_resource_id=%llu",
               hname, (unsigned long long)mt8_rt_function_handle_gpu_resource_id(hBox));
    }
    {
        MT8RTFunctionHandle missing = NULL;
        char merr[256]; merr[0] = 0;
        int mrc = mt8_rt_pipeline_get_function_handle(pipeProc, "no_such_group", &missing, merr, sizeof(merr));
        expect(mrc != MT8_RT_OK && missing == NULL, "shader-group handle query for unknown name rejected (rc=%d, '%s')", mrc, merr);
    }

    MT8RTIntersectionTable iftBox = NULL, iftTri = NULL;
    MT8RTVisibleTable vft = NULL;
    rc = mt8_rt_intersection_table_create(pipeProc, 2, &iftBox, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && iftBox && mt8_rt_intersection_table_function_count(iftBox) == 2 && mt8_rt_intersection_table_gpu_resource_id(iftBox) != 0,
                "intersection function table create #1 (2 entries, res_id=%llu)", (unsigned long long)mt8_rt_intersection_table_gpu_resource_id(iftBox)))
        return 1;
    rc = mt8_rt_intersection_table_set_function(iftBox, 0, hBox);
    rc |= mt8_rt_intersection_table_set_opaque_triangle_signature(iftBox, 1, MT8_RT_IF_SIGNATURE_TRIANGLE_DATA | MT8_RT_IF_SIGNATURE_INSTANCING);
    expect(rc == MT8_RT_OK, "intersection table #1 populate: [0]=box_procedural handle, [1]=opaque triangle builtin signature (triangle_data|instancing)");

    rc = mt8_rt_intersection_table_create(pipeProc, 2, &iftTri, err, sizeof(err));
    rc |= mt8_rt_intersection_table_set_function(iftTri, 0, hReject);
    rc |= mt8_rt_intersection_table_set_function(iftTri, 1, hAccept);
    expect(rc == MT8_RT_OK && iftTri != NULL, "intersection table #2 populate: [0]=tri_reject (reject near), [1]=tri_accept (accept far)");

    rc = mt8_rt_visible_table_create(pipeProc, 2, &vft, err, sizeof(err));
    rc |= mt8_rt_visible_table_set_function(vft, 0, hCallDouble);
    rc |= mt8_rt_visible_table_set_function(vft, 1, hCallOffset);
    expect(rc == MT8_RT_OK && vft != NULL && mt8_rt_visible_table_function_count(vft) == 2 && mt8_rt_visible_table_gpu_resource_id(vft) != 0,
           "visible/callable function table populate: [0]=callable_double, [1]=callable_offset, res_id=%llu",
           (unsigned long long)mt8_rt_visible_table_gpu_resource_id(vft));

    /* Wrong-kind handle rejection (callable handle into intersection table). */
    {
        int wrc = mt8_rt_intersection_table_set_function(iftTri, 0, hCallDouble);
        expect(wrc == MT8_RT_ERR_STATE, "callable handle rejected when bound into intersection table slot (rc=%d)", wrc);
    }

    MT8RTArgTable argsOpaque = NULL, argsProc = NULL, argsTriProc = NULL;
    rc = mt8_rt_argtable_create(ctx, 8, 0, 0, &argsOpaque, err, sizeof(err));
    rc |= mt8_rt_argtable_create(ctx, 8, 0, 0, &argsProc, err, sizeof(err));
    rc |= mt8_rt_argtable_create(ctx, 8, 0, 0, &argsTriProc, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && argsOpaque && argsProc && argsTriProc, "MTL4 argument tables created (3 x 8 buffer bindings)%s", rc ? err : ""))
        return 1;
    rc = mt8_rt_argtable_set_accel(argsOpaque, 0, tlasMain);
    rc |= mt8_rt_argtable_set_buffer_address(argsOpaque, 1, rayOpaqueBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_buffer_address(argsOpaque, 2, outOpaqueBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_buffer_address(argsOpaque, 3, countOpaqueBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_accel(argsProc, 0, tlasProc);
    rc |= mt8_rt_argtable_set_intersection_table(argsProc, 1, iftBox);
    rc |= mt8_rt_argtable_set_visible_table(argsProc, 2, vft);
    rc |= mt8_rt_argtable_set_buffer_address(argsProc, 3, rayBoxBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_buffer_address(argsProc, 4, outProcBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_buffer_address(argsProc, 5, countProcBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_accel(argsTriProc, 0, tlasTriProc);
    rc |= mt8_rt_argtable_set_intersection_table(argsTriProc, 1, iftTri);
    rc |= mt8_rt_argtable_set_visible_table(argsTriProc, 2, vft);
    rc |= mt8_rt_argtable_set_buffer_address(argsTriProc, 3, rayTriBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_buffer_address(argsTriProc, 4, outTriProcBuf.gpuAddress);
    rc |= mt8_rt_argtable_set_buffer_address(argsTriProc, 5, countProcBuf.gpuAddress);
    expect(rc == MT8_RT_OK, "argument table bindings: TLAS resource-ID, IFT/VFT resource-IDs, ray/output/count GPU addresses (%s)", rc ? "failed" : "ok");

    /* ------------------------------------------------------------------ */
    /* 6. Scratch buffers, timestamps, fence + first GPU build/trace       */
    /* ------------------------------------------------------------------ */
    NSUInteger opaqueScratchLen = (NSUInteger)MAX(sOpaque.build_scratch_size, (uint64_t)256);
    NSUInteger bboxScratchLen = (NSUInteger)MAX(sBBox.build_scratch_size, (uint64_t)256);
    NSUInteger procScratchLen = (NSUInteger)MAX(sProc.build_scratch_size, (uint64_t)256);
    NSUInteger tlasScratchLen = (NSUInteger)MAX(sTlas.build_scratch_size, (uint64_t)256);
    id<MTLBuffer> scratchOpaque = [dev newBufferWithLength:opaqueScratchLen options:MTLResourceStorageModeShared];
    id<MTLBuffer> scratchBBox = [dev newBufferWithLength:bboxScratchLen options:MTLResourceStorageModeShared];
    id<MTLBuffer> scratchProc = [dev newBufferWithLength:procScratchLen options:MTLResourceStorageModeShared];
    id<MTLBuffer> scratchTlas = [dev newBufferWithLength:tlasScratchLen options:MTLResourceStorageModeShared];
    scratchOpaque.label = @"rt scratch opaque";
    for (id<MTLBuffer> sb in @[ scratchOpaque, scratchBBox, scratchProc, scratchTlas ]) {
        rc = mt8_rt_context_add_resident_buffer(ctx, (__bridge void *)sb, err, sizeof(err));
        if (!expect(rc == MT8_RT_OK, "registered scratch buffer in context residency set%s%s", rc ? " err=" : "", rc ? err : ""))
            return 1;
    }

    MT8RTTimestampPool tsPool = NULL;
    rc = mt8_rt_timestamp_pool_create(ctx, 8, "rt-selftest-ts", &tsPool, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && tsPool && mt8_rt_timestamp_pool_count(tsPool) == 8, "MTL4CounterHeap timestamp pool create (8 entries)%s%s",
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    MT8RTFence fence = NULL;
    rc = mt8_rt_fence_create(ctx, &fence, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && fence, "MTLSharedEvent fence create%s%s", rc ? " err=" : "", rc ? err : "")) return 1;

    memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
    memset(outProcBuf.contents, 0xCC, sizeof(HitOut) * 2);
    memset(outTriProcBuf.contents, 0xCC, sizeof(HitOut) * 2);

    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    [cb beginCommandBufferWithAllocator:alloc];
    MT8RTCommand rcmd = NULL;
    err[0] = 0;
    rc = mt8_rt_command_begin(ctx, (__bridge void *)cb, "rt build+trace", &rcmd, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && rcmd, "RT command begin (owned encoder on caller MTL4CommandBuffer)%s%s", rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_cmd_write_timestamp(rcmd, tsPool, 0, 1);
    rc |= mt8_rt_cmd_build(rcmd, blasOpaque, scratchOpaque.gpuAddress, scratchOpaque.length, err, sizeof(err));
    rc |= mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
    rc |= mt8_rt_cmd_build(rcmd, tlasMain, scratchTlas.gpuAddress, scratchTlas.length, err, sizeof(err));
    rc |= mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
    rc |= mt8_rt_cmd_build(rcmd, blasBBox, scratchBBox.gpuAddress, scratchBBox.length, err, sizeof(err));
    rc |= mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
    rc |= mt8_rt_cmd_build(rcmd, tlasProc, scratchTlas.gpuAddress, scratchTlas.length, err, sizeof(err));
    rc |= mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
    rc |= mt8_rt_cmd_build(rcmd, blasProc, scratchProc.gpuAddress, scratchProc.length, err, sizeof(err));
    rc |= mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE);
    rc |= mt8_rt_cmd_build(rcmd, tlasTriProc, scratchTlas.gpuAddress, scratchTlas.length, err, sizeof(err));
    rc |= mt8_rt_cmd_barrier(rcmd, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE);
    rc |= mt8_rt_cmd_write_timestamp(rcmd, tsPool, 1, 1);
    rc |= mt8_rt_cmd_trace_rays(rcmd, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err));
    rc |= mt8_rt_cmd_trace_rays(rcmd, pipeProc, argsProc, 2, 1, 1, 2, 1, 1, err, sizeof(err));
    rc |= mt8_rt_cmd_trace_rays(rcmd, pipeProc, argsTriProc, 2, 1, 1, 2, 1, 1, err, sizeof(err));
    rc |= mt8_rt_cmd_write_timestamp(rcmd, tsPool, 2, 1);
    if (!expect(rc == MT8_RT_OK, "record GPU build (3 BLAS + 3 TLAS, barriers) and 3 ray-trace dispatches with timestamps%s%s",
                rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_command_end(rcmd, err, sizeof(err));
    [cb endCommandBuffer];
    uint64_t fenceVal = 0, serial = 0;
    rc = mt8_rt_context_submit(ctx, (__bridge void *)cb, fence, "build+trace", &fenceVal, &serial, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && fenceVal == 1 && serial == 1, "MTL4 queue submit with feedback, fence value=%llu, retire serial=%llu%s%s",
                (unsigned long long)fenceVal, (unsigned long long)serial, rc ? " err=" : "", rc ? err : ""))
        return 1;
    rc = mt8_rt_fence_wait(fence, fenceVal, 10000);
    if (!expect(rc == MT8_RT_OK && mt8_rt_fence_signaled_value(fence) >= fenceVal, "GPU completion fence signaled (value=%llu, signaled=%llu, rc=%d)",
                (unsigned long long)fenceVal, (unsigned long long)mt8_rt_fence_signaled_value(fence), rc))
        return 1;

    /* Completion feedback (MTL4CommitFeedback GPUStartTime/GPUEndTime). */
    double gpuStart = 0.0, gpuEnd = 0.0;
    int frc = MT8_RT_NOT_READY;
    for (int i = 0; i < 500; i++) {
        frc = mt8_rt_context_commit_feedback(ctx, serial, &gpuStart, &gpuEnd, err, sizeof(err));
        if (frc != MT8_RT_NOT_READY) break;
        usleep(2000);
    }
    expect(frc == MT8_RT_OK && gpuStart > 0.0 && gpuEnd >= gpuStart && gpuEnd - gpuStart < 10.0,
           "MTL4CommitFeedback received for serial %llu: GPUStart=%.6f GPUEnd=%.6f duration=%.3f ms",
           (unsigned long long)serial, gpuStart, gpuEnd, (gpuEnd - gpuStart) * 1000.0);

    /* GPU timestamps (MTL4CounterHeap). */
    {
        uint64_t ticks[3] = {0, 0, 0};
        int trc = mt8_rt_timestamp_pool_resolve(tsPool, 0, 3, ticks, err, sizeof(err));
        uint64_t hz = 0;
        mt8_rt_context_timestamp_frequency(ctx, &hz);
        double buildUs = hz ? (double)(ticks[1] - ticks[0]) * 1e6 / (double)hz : 0.0;
        double traceUs = hz ? (double)(ticks[2] - ticks[1]) * 1e6 / (double)hz : 0.0;
        expect(trc == MT8_RT_OK && ticks[0] > 0 && ticks[0] <= ticks[1] && ticks[1] <= ticks[2] && ticks[2] > ticks[0],
               "GPU timestamps resolved after completion: t0=%llu t1=%llu t2=%llu (monotonic, build=%.2f us, trace=%.2f us @ %llu Hz)",
               (unsigned long long)ticks[0], (unsigned long long)ticks[1], (unsigned long long)ticks[2], buildUs, traceUs,
               (unsigned long long)hz);
    }

    /* ------------------------------------------------------------------ */
    /* 7. Validate ray-trace results                                        */
    /* ------------------------------------------------------------------ */
    HitOut *ho = (HitOut *)outOpaqueBuf.contents;
    printf("[MT8-NATIVE-RT] INFO opaque ray0: type=%u prim=%u geom=%u inst=%u user=%u dist=%.6f bary=(%.4f,%.4f) front=%u\n",
           ho[0].type, ho[0].primitive_id, ho[0].geometry_id, ho[0].instance_id, ho[0].user_instance_id,
           ho[0].distance, ho[0].bary_x, ho[0].bary_y, ho[0].front_facing);
    printf("[MT8-NATIVE-RT] INFO opaque ray1: type=%u dist=%f\n", ho[1].type, ho[1].distance);
    printf("[MT8-NATIVE-RT] INFO opaque ray2: type=%u prim=%u geom=%u inst=%u user=%u dist=%.6f\n",
           ho[2].type, ho[2].primitive_id, ho[2].geometry_id, ho[2].instance_id, ho[2].user_instance_id, ho[2].distance);
    printf("[MT8-NATIVE-RT] INFO opaque ray3: type=%u dist=%f\n", ho[3].type, ho[3].distance);
    printf("[MT8-NATIVE-RT] INFO opaque ray4: type=%u geom=%u dist=%.6f\n", ho[4].type, ho[4].geometry_id, ho[4].distance);

    expect(ho[0].type == HIT_TRIANGLE && ho[0].primitive_id == 0 && ho[0].geometry_id == 0 && ho[0].instance_id == 0 &&
               ho[0].user_instance_id == 7 && nearf(ho[0].distance, 1.0f, 1e-5f),
           "ray0 HIT: triangle primitive=0 geometry=0 instance=0 user_id=7 distance=%.6f (expect 1.0)", ho[0].distance);
    expect(ho[1].type == HIT_NONE && !isfinite(ho[1].distance),
           "ray1 MISS: type=none distance=%f (non-finite as expected)", ho[1].distance);
    expect(ho[2].type == HIT_TRIANGLE && ho[2].primitive_id == 0 && ho[2].geometry_id == 1 && ho[2].instance_id == 0 &&
               ho[2].user_instance_id == 7 && nearf(ho[2].distance, 5.0f, 1e-5f),
           "ray2 HIT second geometry (multi-geometry BLAS): triangle primitive=0 geometry=1 instance=0 distance=%.6f (expect 5.0)", ho[2].distance);
    expect(ho[3].type == HIT_NONE, "ray3 MISS: type=none");
    expect(ho[4].type == HIT_TRIANGLE && ho[4].geometry_id == 1 && nearf(ho[4].distance, 1.0f, 1e-5f),
           "ray4 back-face HIT (triangle culling disabled): triangle geometry=1 distance=%.6f (expect 1.0)", ho[4].distance);
    {
        /* Ray0 passes through barycentric point (0.25, 0.25, 0.50) of triangle (-1,-1),(1,-1),(0,1). */
        float b0 = ho[0].bary_x, b1 = ho[0].bary_y, b2 = 1.0f - b0 - b1;
        float sorted[3] = {b0, b1, b2};
        for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) if (sorted[j] < sorted[i]) { float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
        expect(nearf(sorted[0], 0.25f, 1e-4f) && nearf(sorted[1], 0.25f, 1e-4f) && nearf(sorted[2], 0.50f, 1e-4f),
               "ray0 triangle barycentrics = (%.5f, %.5f, %.5f) matches (0.25, 0.25, 0.50)", b0, b1, b2);
    }
    expect(ho[0].front_facing == 0 || ho[0].front_facing == 1, "ray0 front_facing flag = %u", ho[0].front_facing);

    HitOut *hp = (HitOut *)outProcBuf.contents;
    printf("[MT8-NATIVE-RT] INFO bbox ray0: type=%u prim=%u geom=%u inst=%u dist=%.6f callable=%.3f\n",
           hp[0].type, hp[0].primitive_id, hp[0].geometry_id, hp[0].instance_id, hp[0].distance, hp[0].callable_value);
    printf("[MT8-NATIVE-RT] INFO bbox ray1: type=%u dist=%f callable=%.3f\n", hp[1].type, hp[1].distance, hp[1].callable_value);
    expect(hp[0].type == HIT_BOUNDING_BOX && hp[0].primitive_id == 0 && hp[0].geometry_id == 0 && hp[0].instance_id == 0 &&
               nearf(hp[0].distance, 0.25f, 1e-6f),
           "procedural bounding-box ray0 HIT via linked intersection function: type=bounding_box primitive=0 geometry=0 instance=0 distance=%.6f (expect 0.25)", hp[0].distance);
    expect(hp[1].type == HIT_NONE, "procedural bounding-box ray1 MISS: type=none");

    expect(nearf(hp[0].callable_value, 6.0f, 1e-5f) && nearf(hp[1].callable_value, 13.0f, 1e-5f),
           "visible/callable function table: callable_double(3)=%.3f (expect 6), callable_offset(3)=%.3f (expect 13)",
           hp[0].callable_value, hp[1].callable_value);

    HitOut *ht = (HitOut *)outTriProcBuf.contents;
    printf("[MT8-NATIVE-RT] INFO nonopaque-tri ray0: type=%u prim=%u geom=%u inst=%u dist=%.6f callable=%.3f\n",
           ht[0].type, ht[0].primitive_id, ht[0].geometry_id, ht[0].instance_id, ht[0].distance, ht[0].callable_value);
    printf("[MT8-NATIVE-RT] INFO nonopaque-tri ray1: type=%u dist=%f\n", ht[1].type, ht[1].distance);
    expect(ht[0].type == HIT_TRIANGLE && ht[0].primitive_id == 0 && ht[0].geometry_id == 1 && ht[0].instance_id == 0 &&
               nearf(ht[0].distance, 3.0f, 1e-5f),
           "non-opaque triangles: IFT[0]=tri_reject skipped near triangle (z=0); IFT[1]=tri_accept hit far triangle geometry=1 distance=%.6f (expect 3.0)", ht[0].distance);
    expect(ht[1].type == HIT_NONE, "non-opaque triangle ray1 MISS: type=none");

    /* ------------------------------------------------------------------ */
    /* 8. Attached-encoder integration path (caller-owned MTL4 encoder)    */
    /* ------------------------------------------------------------------ */
    {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        id<MTL4ComputeCommandEncoder> enc = [c2 computeCommandEncoder];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_attach_encoder(ctx, (__bridge void *)enc, "rt-attached", &rc2, err, sizeof(err));
        int rcT = rc ? rc : mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err));
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rc;
        [enc endEncoding]; /* attached encoder remains caller-owned */
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "attached", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 1.0f, 1e-5f) &&
                   h2[1].type == HIT_NONE && h2[2].geometry_id == 1 && nearf(h2[2].distance, 5.0f, 1e-5f) && h2[3].type == HIT_NONE,
               "attached-encoder path (renderer-owned MTL4ComputeCommandEncoder, attach -> trace -> end -> renderer endEncoding) reproduces hit/miss/hit/miss");
    }
    {
        /* Direct threadgroups dispatch variant on the attached path. */
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        id<MTL4ComputeCommandEncoder> enc = [c2 computeCommandEncoder];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_attach_encoder(ctx, (__bridge void *)enc, "rt-attached-tg", &rc2, err, sizeof(err));
        int rcT = rc;
        if (!rcT) {
            MT8RTTraceDesc td;
            memset(&td, 0, sizeof(td));
            td.struct_size = sizeof(td);
            td.flags = MT8_RT_TRACE_FLAG_THREADGROUPS;
            td.args = argsOpaque;
            td.threads_per_grid[0] = 1; td.threads_per_grid[1] = 1; td.threads_per_grid[2] = 1;
            td.threads_per_threadgroup[0] = 5; td.threads_per_threadgroup[1] = 1; td.threads_per_threadgroup[2] = 1;
            rcT = mt8_rt_cmd_trace(rc2, pipeOpaque, &td, err, sizeof(err));
        }
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rc;
        [enc endEncoding];
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "attached-tg", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 1.0f, 1e-5f),
               "threadgroups dispatch variant (MT8_RT_TRACE_FLAG_THREADGROUPS grid=1x1x1 tg=5x1x1) reproduces ray0 hit at 1.0");
    }
    if (pipeLegacy) {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "legacy-pipe-trace", &rc2, err, sizeof(err));
        int rcT = rc ? rc : mt8_rt_cmd_trace_rays(rc2, pipeLegacy, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err));
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rc;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "legacy-pipe", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 1.0f, 1e-5f) && h2[2].geometry_id == 1,
               "legacy linkedFunctions-fallback pipeline traces the same TLAS correctly");
    }

    /* ------------------------------------------------------------------ */
    /* 8b. Renderer-owned object wrappers: argument table + MTLLibrary     */
    /* ------------------------------------------------------------------ */
    {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 8;
        atd.initializeBindings = YES;
        NSError *we = nil;
        id<MTL4ArgumentTable> rawTable = [dev newArgumentTableWithDescriptor:atd error:&we];
        MT8RTArgTable wrapped = NULL;
        err[0] = 0;
        int wrc = rawTable ? mt8_rt_argtable_wrap(ctx, (__bridge void *)rawTable, &wrapped, err, sizeof(err)) : MT8_RT_ERR_METAL;
        if (wrc == MT8_RT_OK) {
            wrc = mt8_rt_argtable_set_accel(wrapped, 0, tlasMain);
            wrc |= mt8_rt_argtable_set_buffer_address(wrapped, 1, rayOpaqueBuf.gpuAddress);
            wrc |= mt8_rt_argtable_set_buffer_address(wrapped, 2, outOpaqueBuf.gpuAddress);
            wrc |= mt8_rt_argtable_set_buffer_address(wrapped, 3, countOpaqueBuf.gpuAddress);
        }
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        if (wrc == MT8_RT_OK) {
            [c2 beginCommandBufferWithAllocator:a2];
            id<MTL4ComputeCommandEncoder> enc = [c2 computeCommandEncoder];
            MT8RTCommand rc2 = NULL;
            int rcA = mt8_rt_command_attach_encoder(ctx, (__bridge void *)enc, "wrapped-args", &rc2, err, sizeof(err));
            int rcT = rcA ? rcA : mt8_rt_cmd_trace_rays(rc2, pipeOpaque, wrapped, 5, 1, 1, 5, 1, 1, err, sizeof(err));
            int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
            [enc endEncoding];
            [c2 endCommandBuffer];
            uint64_t fv = 0, ser = 0;
            int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "wrapped-args", &fv, &ser, err, sizeof(err));
            int rcW2 = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
            wrc = (rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW2 == MT8_RT_OK) ? MT8_RT_OK : MT8_RT_ERR_METAL;
        }
        if (wrapped) mt8_rt_argtable_destroy(wrapped);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(wrc == MT8_RT_OK && rawTable != nil && h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 1.0f, 1e-5f) &&
                   h2[2].geometry_id == 1 && nearf(h2[2].distance, 5.0f, 1e-5f) && h2[1].type == HIT_NONE,
               "argtable wrap: renderer-owned MTL4ArgumentTable bound through RT wrapper traces hits at 1.0/5.0");
    }
    {
        NSError *we = nil;
        MTLCompileOptions *wo = [MTLCompileOptions new];
        wo.mathMode = MTLMathModeSafe;
        id<MTLLibrary> rawLib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kRTMSL] options:wo error:&we];
        MT8RTLibrary wrappedLib = NULL;
        err[0] = 0;
        int wrc = rawLib ? mt8_rt_library_wrap(ctx, (__bridge void *)rawLib, "wrapped-raw-library", &wrappedLib, err, sizeof(err)) : MT8_RT_ERR_METAL;
        MT8RTPipeline wp = NULL;
        if (wrc == MT8_RT_OK) {
            MT8RTPipelineDesc wpd;
            memset(&wpd, 0, sizeof(wpd));
            wpd.struct_size = sizeof(wpd);
            wpd.library = wrappedLib;
            wpd.kernel_name = "rt_trace_opaque";
            wpd.label = "wrapped-lib-pipeline";
            wrc = mt8_rt_pipeline_create(ctx, &wpd, &wp, err, sizeof(err));
        }
        expect(wrc == MT8_RT_OK && wrappedLib && wp && mt8_rt_library_function_count(wrappedLib) == 7,
               "library wrap: renderer/AOT id<MTLLibrary> wrapped (%u functions) and compiled into a trace pipeline",
               mt8_rt_library_function_count(wrappedLib));
        if (wp) mt8_rt_pipeline_destroy(wp);
        if (wrappedLib) mt8_rt_library_destroy(wrappedLib);
    }

    /* ------------------------------------------------------------------ */
    /* 9. Refit: in-place vertex update, then updated-descriptor refit     */
    /* ------------------------------------------------------------------ */
    {
        /* Move opaque geometry 0 (vertices 0..2) from z=0 to z=4 in the shared vertex buffer. */
        V3 *vp = (V3 *)vb.contents;
        vp[0].z = 4.0f; vp[1].z = 4.0f; vp[2].z = 4.0f;
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "refit-inplace", &rc2, err, sizeof(err));
        int rcR = rc ? rc : mt8_rt_cmd_refit(rc2, blasOpaque, NULL, scratchOpaque.gpuAddress, scratchOpaque.length, MT8_RT_REFIT_OPTION_VERTEX_DATA, err, sizeof(err));
        rcR = (rcR == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE) : rcR;
        rcR = (rcR == MT8_RT_OK) ? mt8_rt_cmd_refit(rc2, tlasMain, NULL, scratchTlas.gpuAddress, scratchTlas.length, MT8_RT_REFIT_OPTION_VERTEX_DATA, err, sizeof(err)) : rcR;
        rcR = (rcR == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE) : rcR;
        int rcT = (rcR == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcR;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "refit-inplace", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcR == MT8_RT_OK && rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && h2[0].geometry_id == 0 && nearf(h2[0].distance, 5.0f, 1e-5f) &&
                   nearf(h2[2].distance, 5.0f, 1e-5f) && nearf(h2[4].distance, 1.0f, 1e-5f) && h2[1].type == HIT_NONE,
               "refit in-place (BLAS + TLAS, option VERTEX_DATA): moved triangle hit distance=%.6f (expect 5.0), far geometry=%.6f",
               h2[0].distance, h2[2].distance);
    }
    {
        /* updated-descriptor refit: geometry 0 now reads vb2 (triangle at z=1); geometry 1 unchanged. */
        MT8RTTriangleGeometryDesc updTris[2];
        updTris[0] = opaqueTris[0];
        updTris[0].vertex_buffer_address = vb2.gpuAddress;
        updTris[0].vertex_buffer_length = vb2.length;
        updTris[1] = opaqueTris[1];
        MT8RTBLASDesc updDesc = blasOpaqueDesc;
        updDesc.triangles = updTris;
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "refit-desc", &rc2, err, sizeof(err));
        int rcR = rc ? rc : mt8_rt_cmd_refit_with_desc(rc2, blasOpaque, &updDesc, NULL, scratchOpaque.gpuAddress, scratchOpaque.length, MT8_RT_REFIT_OPTION_VERTEX_DATA, err, sizeof(err));
        rcR = (rcR == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE) : rcR;
        rcR = (rcR == MT8_RT_OK) ? mt8_rt_cmd_refit(rc2, tlasMain, NULL, scratchTlas.gpuAddress, scratchTlas.length, MT8_RT_REFIT_OPTION_VERTEX_DATA, err, sizeof(err)) : rcR;
        rcR = (rcR == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE) : rcR;
        int rcT = (rcR == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcR;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "refit-desc", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcR == MT8_RT_OK && rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 2.0f, 1e-5f) && nearf(h2[2].distance, 5.0f, 1e-5f),
               "refit with updated descriptor (new vertex buffer address, triangle at z=1): ray0 distance=%.6f (expect 2.0), ray2 distance=%.6f",
               h2[0].distance, h2[2].distance);
    }

    /* ------------------------------------------------------------------ */
    /* 10. Compacted size query, copy, copyAndCompact                       */
    /* ------------------------------------------------------------------ */
    uint64_t tlasCompacted = 0;
    {
        memset(sizeBuf.contents, 0, 64);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "compact-size", &rc2, err, sizeof(err));
        int rcQ = rc ? rc : mt8_rt_cmd_write_compacted_size(rc2, tlasMain, sizeBuf.gpuAddress, 8, err, sizeof(err));
        rcQ = (rcQ == MT8_RT_OK) ? mt8_rt_cmd_write_compacted_size(rc2, blasOpaque, sizeBuf.gpuAddress + 8, 8, err, sizeof(err)) : rcQ;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcQ;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "compact-size", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        uint64_t *sizes = (uint64_t *)sizeBuf.contents;
        tlasCompacted = sizes[0];
        uint64_t blasCompacted = sizes[1];
        uint64_t tlasAlloc = mt8_rt_accel_size(tlasMain);
        uint64_t blasAlloc = mt8_rt_accel_size(blasOpaque);
        expect(rcQ == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   tlasCompacted > 0 && tlasCompacted <= tlasAlloc && blasCompacted > 0 && blasCompacted <= blasAlloc,
               "writeCompactedAccelerationStructureSize: TLAS compacted=%llu bytes (orig %llu), BLAS compacted=%llu bytes (orig %llu)",
               (unsigned long long)tlasCompacted, (unsigned long long)tlasAlloc, (unsigned long long)blasCompacted, (unsigned long long)blasAlloc);
    }

    MT8RTAccel tlasCopy = NULL, tlasCompact = NULL;
    rc = mt8_rt_accel_create_empty(ctx, mt8_rt_accel_size(tlasMain), MT8_RT_ACCEL_KIND_TLAS, "tlas-copy", &tlasCopy, err, sizeof(err));
    rc |= mt8_rt_accel_create_empty(ctx, tlasCompacted, MT8_RT_ACCEL_KIND_TLAS, "tlas-compact", &tlasCompact, err, sizeof(err));
    if (!expect(rc == MT8_RT_OK && tlasCopy && tlasCompact && mt8_rt_accel_kind(tlasCompact) == MT8_RT_ACCEL_KIND_TLAS &&
                mt8_rt_accel_size(tlasCompact) >= tlasCompacted,
                "empty destination accel allocation: copy dst=%llu bytes, compact dst=%llu bytes (compacted size %llu)",
                (unsigned long long)mt8_rt_accel_size(tlasCopy), (unsigned long long)mt8_rt_accel_size(tlasCompact),
                (unsigned long long)tlasCompacted))
        return 1;

    {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "copy+compact", &rc2, err, sizeof(err));
        int rcC = rc ? rc : mt8_rt_cmd_copy(rc2, tlasMain, tlasCopy, err, sizeof(err));
        rcC = (rcC == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION, MT8_RT_VISIBILITY_DEVICE) : rcC;
        rcC = (rcC == MT8_RT_OK) ? mt8_rt_cmd_copy_compact(rc2, tlasMain, tlasCompact, err, sizeof(err)) : rcC;
        rcC = (rcC == MT8_RT_OK) ? mt8_rt_argtable_set_accel(argsOpaque, 0, tlasCopy) : rcC;
        rcC = (rcC == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE) : rcC;
        int rcT = (rcC == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcC;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "copy+compact", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcC == MT8_RT_OK && rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 2.0f, 1e-5f) && h2[2].geometry_id == 1 && nearf(h2[2].distance, 5.0f, 1e-5f),
               "copyAccelerationStructure + copyAndCompactAccelerationStructure encoded; trace against copied TLAS hits ray0 at %.6f",
               h2[0].distance);
    }
    {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "trace-compact", &rc2, err, sizeof(err));
        int rcB = rc ? rc : mt8_rt_argtable_set_accel(argsOpaque, 0, tlasCompact);
        int rcT = (rcB == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcB;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "trace-compact", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcB == MT8_RT_OK && rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 2.0f, 1e-5f) && nearf(h2[2].distance, 5.0f, 1e-5f) && h2[1].type == HIT_NONE,
               "trace against copy-and-compacted TLAS (size %llu) reproduces ray0=%.6f ray2=%.6f",
               (unsigned long long)tlasCompacted, h2[0].distance, h2[2].distance);
    }

    /* ------------------------------------------------------------------ */
    /* 909. GPU-driven TLAS instance count + indirect dispatch             */
    /* ------------------------------------------------------------------ */
    MT8RTAccel itlas = NULL;
    {
        /* Slot 00: blasOpaque transformed by translation (0,0,0); slot 01 unused. Count buffer starts at 1. */
        MT8RTInstanceIndirect indInst;
        MT8RTInstanceIndirectDesc indDesc;
        memset(&indDesc, 0, sizeof(indDesc));
        indDesc.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING | MT8_RT_INSTANCE_OPTION_OPAQUE;
        indDesc.mask = 0xFF;
        indDesc.user_id = 9;
        indDesc.acceleration_structure_id = mt8_rt_accel_gpu_resource_id(blasOpaque);
        mt8_rt_instance_indirect_init(&indInst, &indDesc);
        memcpy(instIndBuf.contents, &indInst, sizeof(indInst));
        memset((uint8_t *)instIndBuf.contents + sizeof(indInst), 0, sizeof(indInst));
        *(uint32_t *)countIndBuf.contents = 1;

        MT8RTLASDesc idsc = tlasMainDesc;
        idsc.instance_count = 2; /* max instance count for GPU-driven count */
        idsc.instance_descriptor_address = instIndBuf.gpuAddress;
        idsc.instance_descriptor_length = sizeof(MT8RTInstanceIndirect) * 2;
        idsc.instance_count_address = countIndBuf.gpuAddress;
        idsc.label = "tlas-indirect-count";
        rc = mt8_rt_tlas_sizes(ctx, &idsc, &sTlas, err, sizeof(err));
        expect(rc == MT8_RT_OK && sTlas.acceleration_structure_size > 0 && sTlas.build_scratch_size > 0,
               "GPU-driven TLAS (MTL4IndirectInstanceAccelerationStructureDescriptor) size query: as=%llu build_scratch=%llu",
               (unsigned long long)sTlas.acceleration_structure_size, (unsigned long long)sTlas.build_scratch_size);
        rc = mt8_rt_tlas_create(ctx, &idsc, 0, &itlas, err, sizeof(err));
        if (!expect(rc == MT8_RT_OK && itlas, "GPU-driven TLAS create (max instances=2, count buffer)%s%s", rc ? " err=" : "", rc ? err : ""))
            return 1;

        /* count=1 -> hit ray0 at 2.0 */
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "indirect-count-1", &rc2, err, sizeof(err));
        int rcB = rc ? rc : mt8_rt_cmd_build(rc2, itlas, scratchTlas.gpuAddress, scratchTlas.length, err, sizeof(err));
        rcB = (rcB == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE) : rcB;
        rcB = (rcB == MT8_RT_OK) ? mt8_rt_argtable_set_accel(argsOpaque, 0, itlas) : rcB;
        int rcT = (rcB == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcB;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "indirect-count-1", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcB == MT8_RT_OK && rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && h2[0].user_instance_id == 9 && nearf(h2[0].distance, 2.0f, 1e-5f) && h2[2].geometry_id == 1,
               "GPU-driven TLAS with instance count=1: ray0 hit distance=%.6f user_id=%u, ray2 geometry=%u",
               h2[0].distance, h2[0].user_instance_id, h2[2].geometry_id);

        /* count=0 -> miss: rebuild TLAS with count buffer zeroed on the CPU timeline (previous GPU work completed). */
        *(uint32_t *)countIndBuf.contents = 0;
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a3 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c3 = [dev newCommandBuffer];
        [c3 beginCommandBufferWithAllocator:a3];
        MT8RTCommand rc3 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c3, "indirect-count-0", &rc3, err, sizeof(err));
        int rcB0 = rc ? rc : mt8_rt_cmd_build(rc3, itlas, scratchTlas.gpuAddress, scratchTlas.length, err, sizeof(err));
        rcB0 = (rcB0 == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc3, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE) : rcB0;
        rcB0 = (rcB0 == MT8_RT_OK) ? mt8_rt_argtable_set_accel(argsOpaque, 0, itlas) : rcB0;
        int rcT0 = (rcB0 == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc3, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcB0;
        int rcE0 = rc3 ? mt8_rt_command_end(rc3, err, sizeof(err)) : rcT0;
        [c3 endCommandBuffer];
        uint64_t fv0 = 0, ser0 = 0;
        int rcS0 = rcE0 ? rcE0 : mt8_rt_context_submit(ctx, (__bridge void *)c3, fence, "indirect-count-0", &fv0, &ser0, err, sizeof(err));
        int rcW0 = rcS0 ? rcS0 : mt8_rt_fence_wait(fence, fv0, 10000);
        HitOut *h3 = (HitOut *)outOpaqueBuf.contents;
        expect(rcB0 == MT8_RT_OK && rcT0 == MT8_RT_OK && rcE0 == MT8_RT_OK && rcS0 == MT8_RT_OK && rcW0 == MT8_RT_OK &&
                   h3[0].type == HIT_NONE && h3[2].type == HIT_NONE,
               "GPU-driven TLAS rebuilt with instance count=0: all rays miss (ray0 type=%u, ray2 type=%u)", h3[0].type, h3[2].type);
    }

    /* Indirect dispatch (dispatchThreadsWithIndirectBuffer / dispatchThreadgroupsWithIndirectBuffer)
     * on a caller-committed command buffer using mt8_rt_context_note_commit. */
    {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        rc = mt8_rt_argtable_set_accel(argsOpaque, 0, tlasMain);
        if (!expect(rc == MT8_RT_OK, "argtable re-bound to main TLAS after GPU-driven TLAS tests")) return 1;
        MTLDispatchThreadsIndirectArguments *da = (MTLDispatchThreadsIndirectArguments *)dispBuf.contents;
        memset(dispBuf.contents, 0, dispBuf.length);
        da->threadsPerGrid[0] = 5; da->threadsPerGrid[1] = 1; da->threadsPerGrid[2] = 1;
        da->threadsPerThreadgroup[0] = 5; da->threadsPerThreadgroup[1] = 1; da->threadsPerThreadgroup[2] = 1;
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "indirect-threads", &rc2, err, sizeof(err));
        int rcT = rc;
        if (!rcT) {
            MT8RTTraceDesc td;
            memset(&td, 0, sizeof(td));
            td.struct_size = sizeof(td);
            td.flags = MT8_RT_TRACE_FLAG_INDIRECT_THREADS;
            td.args = argsOpaque;
            td.indirect_dispatch_address = dispBuf.gpuAddress;
            rcT = mt8_rt_cmd_trace(rc2, pipeOpaque, &td, err, sizeof(err));
        }
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        id<MTL4CommandBuffer> bufs[] = { c2 };
        [rtQueue commit:bufs count:1 options:[MTL4CommitOptions new]];
        uint64_t nser = 0;
        int rcN = mt8_rt_context_note_commit(ctx, &nser);
        int rcW = mt8_rt_context_wait_serial(ctx, nser, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcN == MT8_RT_OK && rcW == MT8_RT_OK && nser > 0 &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 2.0f, 1e-5f) && h2[1].type == HIT_NONE &&
                   h2[2].geometry_id == 1 && nearf(h2[2].distance, 5.0f, 1e-5f) && h2[3].type == HIT_NONE,
               "indirect dispatchThreadsWithIndirectBuffer (GPU grid 5x1x1, tg 5x1x1) + caller commit + note_commit(serial=%llu) reproduces ray results",
               (unsigned long long)nser);
    }
    {
        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        MTLDispatchThreadgroupsIndirectArguments *dg = (MTLDispatchThreadgroupsIndirectArguments *)dispBuf.contents;
        memset(dispBuf.contents, 0, dispBuf.length);
        dg->threadgroupsPerGrid[0] = 1; dg->threadgroupsPerGrid[1] = 1; dg->threadgroupsPerGrid[2] = 1;
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "indirect-threadgroups", &rc2, err, sizeof(err));
        int rcT = rc;
        if (!rcT) {
            MT8RTTraceDesc td;
            memset(&td, 0, sizeof(td));
            td.struct_size = sizeof(td);
            td.flags = MT8_RT_TRACE_FLAG_INDIRECT_THREADGROUPS;
            td.args = argsOpaque;
            td.indirect_dispatch_address = dispBuf.gpuAddress;
            td.threads_per_threadgroup[0] = 5; td.threads_per_threadgroup[1] = 1; td.threads_per_threadgroup[2] = 1;
            rcT = mt8_rt_cmd_trace(rc2, pipeOpaque, &td, err, sizeof(err));
        }
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "indirect-threadgroups", &fv, &ser, err, sizeof(err));
        int rcW = rcS ? rcS : mt8_rt_fence_wait(fence, fv, 10000);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK &&
                   h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 2.0f, 1e-5f) && h2[2].geometry_id == 1,
               "indirect dispatchThreadgroupsWithIndirectBuffer (GPU threadgroups 1x1x1, tg 5x1x1) reproduces ray0=%.6f ray2 geom=%u",
               h2[0].distance, h2[2].geometry_id);
    }

    /* ------------------------------------------------------------------ */
    /* 11. Invalid-handle rejection, deferred retire, immediate destroy    */
    /* ------------------------------------------------------------------ */
    MT8RTStats st0, st1, st2;
    mt8_rt_context_stats(ctx, &st0);
    {
        int brc = mt8_rt_argtable_set_accel(argsOpaque, 0, (MT8RTAccel)pipeOpaque); /* wrong kind: pipeline as accel */
        mt8_rt_context_stats(ctx, &st1);
        expect(brc == MT8_RT_ERR_STATE && st1.rejected_invalid_handles == st0.rejected_invalid_handles + 1,
               "wrong-kind handle rejected safely (pipeline handle passed as accel: rc=%d, rejected_invalid_handles %llu -> %llu)",
               brc, (unsigned long long)st0.rejected_invalid_handles, (unsigned long long)st1.rejected_invalid_handles);
    }

    MT8RTAccel tlasRetire = NULL;
    {
        rc = mt8_rt_accel_create_empty(ctx, mt8_rt_accel_size(tlasMain), MT8_RT_ACCEL_KIND_TLAS, "tlas-retire", &tlasRetire, err, sizeof(err));
        if (!expect(rc == MT8_RT_OK && tlasRetire, "empty TLAS created for completion-safe retire test")) return 1;

        MT8RTInstanceIndirect rinstsolid;
        MT8RTInstanceIndirectDesc rdesc;
        memset(&rdesc, 0, sizeof(rdesc));
        rdesc.options = MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING | MT8_RT_INSTANCE_OPTION_OPAQUE;
        rdesc.mask = 0xFF;
        rdesc.user_id = 3;
        rdesc.acceleration_structure_id = mt8_rt_accel_gpu_resource_id(blasOpaque);
        mt8_rt_instance_indirect_init(&rinstsolid, &rdesc);
        memcpy(instRetireBuf.contents, &rinstsolid, sizeof(rinstsolid));
        MT8RTLASDesc rldesc = tlasMainDesc;
        rldesc.flags = 0;
        rldesc.instance_descriptor_address = instRetireBuf.gpuAddress;
        MT8RTAccel tlasSource = NULL;
        rc = mt8_rt_tlas_create(ctx, &rldesc, 0, &tlasSource, err, sizeof(err));
        if (!expect(rc == MT8_RT_OK && tlasSource, "source TLAS created for retire test")) return 1;
        /* Build source TLAS + trace so source becomes valid, then in next commit copy source->tlasRetire and trace it. */
        id<MTL4CommandAllocator> ab = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cbb = [dev newCommandBuffer];
        [cbb beginCommandBufferWithAllocator:ab];
        MT8RTCommand rb = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)cbb, "retire-src-build", &rb, err, sizeof(err));
        int rbT = rc ? rc : mt8_rt_cmd_build(rb, tlasSource, scratchTlas.gpuAddress, scratchTlas.length, err, sizeof(err));
        int rbE = rb ? mt8_rt_command_end(rb, err, sizeof(err)) : rbT;
        [cbb endCommandBuffer];
        uint64_t fv = 0, ser = 0;
        int rbS = rbE ? rbE : mt8_rt_context_submit(ctx, (__bridge void *)cbb, fence, "retire-src-build", &fv, &ser, err, sizeof(err));
        int rbW = rbS ? rbS : mt8_rt_fence_wait(fence, fv, 10000);
        if (!expect(rbT == MT8_RT_OK && rbE == MT8_RT_OK && rbS == MT8_RT_OK && rbW == MT8_RT_OK, "source TLAS built for retire test")) return 1;

        memset(outOpaqueBuf.contents, 0xCC, sizeof(HitOut) * 5);
        id<MTL4CommandAllocator> a2 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> c2 = [dev newCommandBuffer];
        [c2 beginCommandBufferWithAllocator:a2];
        MT8RTCommand rc2 = NULL;
        err[0] = 0;
        rc = mt8_rt_command_begin(ctx, (__bridge void *)c2, "retire-inflight", &rc2, err, sizeof(err));
        int rcC = rc ? rc : mt8_rt_cmd_copy(rc2, tlasSource, tlasRetire, err, sizeof(err));
        rcC = (rcC == MT8_RT_OK) ? mt8_rt_cmd_barrier(rc2, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH, MT8_RT_VISIBILITY_DEVICE) : rcC;
        rcC = (rcC == MT8_RT_OK) ? mt8_rt_argtable_set_accel(argsOpaque, 0, tlasRetire) : rcC;
        int rcT = (rcC == MT8_RT_OK) ? mt8_rt_cmd_trace_rays(rc2, pipeOpaque, argsOpaque, 5, 1, 1, 5, 1, 1, err, sizeof(err)) : rcC;
        int rcE = rc2 ? mt8_rt_command_end(rc2, err, sizeof(err)) : rcT;
        [c2 endCommandBuffer];
        uint64_t fv2 = 0, ser2 = 0;
        int rcS = rcE ? rcE : mt8_rt_context_submit(ctx, (__bridge void *)c2, fence, "retire-inflight", &fv2, &ser2, err, sizeof(err));
        /* Retire tlasRetire while the commit that uses it is still in flight.
         * The preserved checkpoint binds a zero-serial retire record to the next committed batch
         * (mt8_rt_context_note_commit), so bind and wait for that serial before reaping. */
        uint64_t retireSerial = 0;
        int rcRet = mt8_rt_accel_retire(tlasRetire, &retireSerial);
        mt8_rt_context_stats(ctx, &st1);
        uint64_t pendingAtRetire = st1.retired_pending;
        uint64_t bindSerial = 0;
        int rcBind = rcRet ? rcRet : mt8_rt_context_note_commit(ctx, &bindSerial);
        int rcW = rcS ? rcS : mt8_rt_context_wait_serial(ctx, ser2, 10000);
        if (rcS == MT8_RT_OK) { (void)mt8_rt_fence_wait(fence, fv2, 10000); }
        if (rcBind == MT8_RT_OK) {
            rcW = rcW ? rcW : mt8_rt_context_wait_serial(ctx, bindSerial, 10000);
        }
        if (rcBind == MT8_RT_OK) mt8_rt_context_reap(ctx, NULL);
        mt8_rt_context_stats(ctx, &st2);
        HitOut *h2 = (HitOut *)outOpaqueBuf.contents;
        expect(rcC == MT8_RT_OK && rcT == MT8_RT_OK && rcE == MT8_RT_OK && rcS == MT8_RT_OK && rcW == MT8_RT_OK && rcRet == MT8_RT_OK &&
                   rcBind == MT8_RT_OK && retireSerial == 0 && bindSerial > ser2 && pendingAtRetire == 1 &&
                   st2.retired_pending == 0 && st2.retired_finalized >= 1 &&
                   mt8_rt_accel_kind(tlasRetire) == 0 && h2[0].type == HIT_TRIANGLE && nearf(h2[0].distance, 2.0f, 1e-5f),
               "completion-safe retire: in-flight serial=%llu retire=%llu bound=%llu pending=%llu -> reaped (retired_finalized=%llu, pending=%llu), trace result preserved ray0=%.6f",
               (unsigned long long)ser2, (unsigned long long)retireSerial, (unsigned long long)bindSerial,
               (unsigned long long)pendingAtRetire, (unsigned long long)st2.retired_finalized,
               (unsigned long long)st2.retired_pending, h2[0].distance);
        tlasRetire = NULL; /* consumed by retire */
        /* Destroy source TLAS (no in-flight work) and rebind argtable. */
        mt8_rt_accel_destroy(tlasSource);
        mt8_rt_argtable_set_accel(argsOpaque, 0, tlasMain);
    }
    {
        uint64_t copySizeBefore = tlasCopy ? mt8_rt_accel_size(tlasCopy) : 0;
        (void)copySizeBefore;
        MT8RTStats before, after;
        mt8_rt_context_stats(ctx, &before);
        mt8_rt_accel_destroy(tlasCopy);
        tlasCopy = NULL;
        mt8_rt_context_stats(ctx, &after);
        expect(after.live_accels == before.live_accels - 1 && after.live_accel_bytes < before.live_accel_bytes,
               "immediate accel destroy updates registry/residency stats (live_accels %llu -> %llu, live_bytes %llu -> %llu)",
               (unsigned long long)before.live_accels, (unsigned long long)after.live_accels,
               (unsigned long long)before.live_accel_bytes, (unsigned long long)after.live_accel_bytes);
    }

    /* ------------------------------------------------------------------ */
    /* 11b. Shared-device/queue/residency (host renderer attachment) path  */
    /* ------------------------------------------------------------------ */
    {
        id<MTL4CommandQueue> sharedQueue = [dev newMTL4CommandQueue];
        id<MTLResidencySet> sharedRS = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        MT8RTContext ctx2 = NULL;
        MT8RTContextDesc cd;
        memset(&cd, 0, sizeof(cd));
        cd.struct_size = sizeof(cd);
        cd.flags = MT8_RT_CONTEXT_ATTACH_DEVICE | MT8_RT_CONTEXT_ATTACH_QUEUE | MT8_RT_CONTEXT_SHARED_RESIDENCY;
        cd.device = (__bridge void *)dev;
        cd.queue = (__bridge void *)sharedQueue;
        cd.residency_set = (__bridge void *)sharedRS;
        cd.label = "attached-renderer-ctx";
        err[0] = 0;
        int crc = mt8_rt_context_create(&ctx2, &cd, err, sizeof(err));
        MT8RTContextInfo ci2;
        memset(&ci2, 0, sizeof(ci2));
        if (crc == MT8_RT_OK) crc = mt8_rt_context_query(ctx2, &ci2);
        MT8RTAccel b2 = NULL;
        if (crc == MT8_RT_OK) crc = mt8_rt_blas_create(ctx2, &blasOpaqueDesc, 0, &b2, err, sizeof(err));
        NSUInteger allocWithAccel = sharedRS ? sharedRS.allocationCount : 0;
        uint64_t b2rid = mt8_rt_accel_gpu_resource_id(b2);
        if (b2) mt8_rt_accel_destroy(b2);
        NSUInteger allocAfterDestroy = sharedRS ? sharedRS.allocationCount : 1;
        if (ctx2) mt8_rt_context_destroy(ctx2);
        expect(crc == MT8_RT_OK && ci2.owns_queue == 0 && ci2.owns_residency == 0 && ci2.queue_is_attached == 1 &&
                   ci2.residency_is_attached == 0 && ci2.owns_device == 0 && b2rid != 0 && allocWithAccel == 1 && allocAfterDestroy == 0,
               "attached context (borrowed device/queue/residency_set): own_q=%u own_r=%u queue_attached=%u blas_res_id=%llu, BLAS added to shared residency (count=%lu) and removed on destroy (count=%lu)",
               ci2.owns_queue, ci2.owns_residency, ci2.queue_is_attached, (unsigned long long)b2rid,
               (unsigned long)allocWithAccel, (unsigned long)allocAfterDestroy);
    }

    /* ------------------------------------------------------------------ */
    /* 12. Stats summary + teardown                                        */
    /* ------------------------------------------------------------------ */
    MT8RTStats st;
    mt8_rt_context_stats(ctx, &st);
    printf("[MT8-NATIVE-RT] INFO stats: builds=%llu refits=%llu copies=%llu copy_compacts=%llu compact_queries=%llu traces=%llu (direct=%llu indirect=%llu) timestamps=%llu commits=%llu live_accels=%llu live_bytes=%llu retired_finalized=%llu rejected=%llu\n",
           (unsigned long long)st.builds_encoded, (unsigned long long)st.refits_encoded, (unsigned long long)st.copies_encoded,
           (unsigned long long)st.copy_compacts_encoded, (unsigned long long)st.compacted_size_queries_encoded,
           (unsigned long long)st.traces_encoded, (unsigned long long)st.direct_traces_encoded, (unsigned long long)st.indirect_traces_encoded,
           (unsigned long long)st.timestamps_written, (unsigned long long)st.commits, (unsigned long long)st.live_accels,
           (unsigned long long)st.live_accel_bytes, (unsigned long long)st.retired_finalized, (unsigned long long)st.rejected_invalid_handles);
    expect(st.builds_encoded >= 7 && st.refits_encoded >= 4 && st.copies_encoded >= 2 && st.copy_compacts_encoded >= 1 &&
               st.traces_encoded >= 11 && st.indirect_traces_encoded >= 2 && st.refits_encoded >= 4 && st.retired_finalized >= 1 &&
               st.rejected_invalid_handles >= 1,
           "activity counters: builds=%llu refits=%llu copies=%llu copy_compacts=%llu traces=%llu indirect_traces=%llu",
           (unsigned long long)st.builds_encoded, (unsigned long long)st.refits_encoded, (unsigned long long)st.copies_encoded,
           (unsigned long long)st.copy_compacts_encoded, (unsigned long long)st.traces_encoded, (unsigned long long)st.indirect_traces_encoded);

    /* Teardown in reverse dependency order. */
    MT8RTAccel accels[] = { blasOpaque, blasBBox, blasProc, tlasMain, tlasProc, tlasTriProc, tlasCompact, itlas };
    for (size_t i = 0; i < sizeof(accels) / sizeof(accels[0]); i++) {
        if (accels[i]) mt8_rt_accel_destroy(accels[i]);
    }
    MT8RTFunctionHandle fhs[] = { hBox, hReject, hAccept, hCallDouble, hCallOffset };
    if (iftBox) mt8_rt_intersection_table_destroy(iftBox);
    if (iftTri) mt8_rt_intersection_table_destroy(iftTri);
    if (vft) mt8_rt_visible_table_destroy(vft);
    for (size_t i = 0; i < sizeof(fhs) / sizeof(fhs[0]); i++) {
        if (fhs[i]) mt8_rt_function_handle_destroy(fhs[i]);
    }
    if (argsOpaque) mt8_rt_argtable_destroy(argsOpaque);
    if (argsProc) mt8_rt_argtable_destroy(argsProc);
    if (argsTriProc) mt8_rt_argtable_destroy(argsTriProc);
    if (pipeOpaque) mt8_rt_pipeline_destroy(pipeOpaque);
    if (pipeProc) mt8_rt_pipeline_destroy(pipeProc);
    if (pipeLegacy) mt8_rt_pipeline_destroy(pipeLegacy);
    if (lib) mt8_rt_library_destroy(lib);
    if (tsPool) mt8_rt_timestamp_pool_destroy(tsPool);
    if (fence) mt8_rt_fence_destroy(fence);
    MT8RTStats endStats;
    mt8_rt_context_stats(ctx, &endStats);
    expect(endStats.live_total == 0 && endStats.live_accels == 0 && endStats.live_pipelines == 0 && endStats.live_argtables == 0 && endStats.live_commands == 0,
           "teardown: registry empty (live_total=%llu, live_accels=%llu, live_pipelines=%llu, live_argtables=%llu, live_commands=%llu, retired_finalized=%llu)",
           (unsigned long long)endStats.live_total, (unsigned long long)endStats.live_accels, (unsigned long long)endStats.live_pipelines,
           (unsigned long long)endStats.live_argtables, (unsigned long long)endStats.live_commands, (unsigned long long)endStats.retired_finalized);
    mt8_rt_context_destroy(ctx);

    if (gFails == 0) printf("selftest PASS checks=%d\n", gChecks);
    else printf("selftest FAIL checks=%d fails=%d\n", gChecks, gFails);
    return gFails == 0 ? 0 : 1;
}

int main(void) {
    @autoreleasepool {
        return run_selftest();
    }
}
