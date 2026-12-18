// MT8 native Metal 4 engine-call replacement foundation (V14A157).
// Objective-C/ARC; C ABI declared in MT8NativeMetal4.h.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#import "MT8NativeMetal4.h"

static void nm_set_error(char *err, size_t cap, const char *format, ...) {
    if (!err || !cap) return;
    va_list ap;
    va_start(ap, format);
    vsnprintf(err, cap, format ? format : "error", ap);
    va_end(ap);
}

static void nm_set_error_c(char *err, size_t cap, const char *text) {
    if (!err || !cap) return;
    snprintf(err, cap, "%s", text ?: "error");
}

static uint64_t nm_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

@class MT8NMGPU;
@class MT8NMFence;

/* Common base for every handle returned by the native Metal 4 backend: the
 * single authoritative registry tracks kind, generation, bytes, in-flight
 * command references, dependency child refs and completion-based retirement. */
@interface MT8NMResourceBase : NSObject
@property (nonatomic, weak) MT8NMGPU *ownerGPU;
@property (nonatomic, strong) id<MTLAllocation> residencyAllocation;
@property (nonatomic, weak) MT8NMResourceBase *parentResource;
@property (nonatomic) uint64_t generation;
@property (nonatomic) uint32_t resourceKind;
@property (nonatomic) int inflightCount;
@property (nonatomic) int childRefs;
@property (nonatomic) BOOL destroyed;
@property (nonatomic) BOOL resident;
@property (nonatomic) uint64_t registeredBytes;
@property (nonatomic, copy) NSString *registryLabel;
- (void)releaseOwnedResourceRefsUnderGPU:(MT8NMGPU *)gpu finalizeList:(NSMutableArray *)list;
@end

@implementation MT8NMResourceBase
- (void)releaseOwnedResourceRefsUnderGPU:(MT8NMGPU *)gpu finalizeList:(NSMutableArray *)list { (void)gpu; (void)list; }
@end

@class MT8NMResourceBase;
@interface MT8NMBuffer : MT8NMResourceBase
@property (nonatomic, strong) id<MTLBuffer> mtl;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic) uint64_t length;
@property (nonatomic) MT8NativeStorage storage;
@property (nonatomic, copy) NSString *label;
@end

@interface MT8NMTexture : MT8NMResourceBase
@property (nonatomic, strong) id<MTLTexture> mtl;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic) uint32_t width;
@property (nonatomic) uint32_t height;
@property (nonatomic) uint32_t mipmaps;
@property (nonatomic) MT8NativePixelFormat format;
@property (nonatomic, copy) NSString *label;
@end

@interface MT8NMTextureView : MT8NMResourceBase
@property (nonatomic, strong) id<MTLTexture> mtl;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic) uint32_t width;
@property (nonatomic) uint32_t height;
@property (nonatomic) MT8NativePixelFormat format;
@end

@interface MT8NMSampler : MT8NMResourceBase
@property (nonatomic, strong) id<MTLSamplerState> state;
@property (nonatomic, strong) MT8NMGPU *gpu;
@end

@interface MT8NMHeap : MT8NMResourceBase
@property (nonatomic, strong) id<MTLHeap> heap;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic) uint64_t size;
@property (nonatomic) uint64_t usedBytes;
@property (nonatomic) MT8NativeStorage storage;
@end

@implementation MT8NMBuffer
@end
@implementation MT8NMTexture
@end
@implementation MT8NMTextureView
@end
@implementation MT8NMSampler
@end
@implementation MT8NMHeap
@end

@interface MT8NMTimestampPool : MT8NMResourceBase
@property (nonatomic, strong) id<MTL4CounterHeap> heap;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic) uint32_t count;
@property (nonatomic, strong) NSMutableData *written;
@property (nonatomic, strong) NSMutableData *available;
@property (nonatomic, strong) MT8NMFence *lastFence;
@property (nonatomic) uint64_t lastFenceValue;
@property (nonatomic) BOOL hasFence;
@end
@implementation MT8NMTimestampPool
@end

@interface MT8NMGPU : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTLResidencySet> residency;
@property (nonatomic, strong) NSMutableArray *retireList;
@property (nonatomic, strong) NSMutableDictionary *registry;
@property (nonatomic) uint64_t nextGeneration;
@property (nonatomic) uint64_t liveTotal, liveBuffers, liveTextures, liveTextureViews, liveSamplers, liveHeaps;
@property (nonatomic) uint64_t liveShaderLibraries, liveComputePipelines, liveRenderPipelines, liveArgumentTables;
@property (nonatomic) uint64_t liveTimestampPools, liveFences, liveCommands, destroyPending, retiredTotal;
@property (nonatomic) uint64_t rejectedInvalidHandles, bindUpdates, committedCommands;
@property (nonatomic) uint64_t bufferBytesLive, textureBytesLive, heapBytesLive;
- (instancetype)init;
- (void)retainInflight:(id)object;
- (void)releaseInflightArray:(NSArray *)objects;
- (void)reapResidency;
- (void)finalizeRetire:(MT8NMResourceBase *)obj;
@end

static void nm_kind_inc(MT8NMGPU *gpu, uint32_t kind) {
    gpu.liveTotal++;
    switch (kind) {
        case MT8_NATIVE_RK_BUFFER: gpu.liveBuffers++; break;
        case MT8_NATIVE_RK_TEXTURE: gpu.liveTextures++; break;
        case MT8_NATIVE_RK_TEXTURE_VIEW: gpu.liveTextureViews++; break;
        case MT8_NATIVE_RK_SAMPLER: gpu.liveSamplers++; break;
        case MT8_NATIVE_RK_HEAP: gpu.liveHeaps++; break;
        case MT8_NATIVE_RK_SHADER_LIBRARY: gpu.liveShaderLibraries++; break;
        case MT8_NATIVE_RK_COMPUTE_PIPELINE: gpu.liveComputePipelines++; break;
        case MT8_NATIVE_RK_RENDER_PIPELINE: gpu.liveRenderPipelines++; break;
        case MT8_NATIVE_RK_ARGUMENT_TABLE: gpu.liveArgumentTables++; break;
        case MT8_NATIVE_RK_TIMESTAMP_POOL: gpu.liveTimestampPools++; break;
        case MT8_NATIVE_RK_FENCE: gpu.liveFences++; break;
        case MT8_NATIVE_RK_COMMAND: gpu.liveCommands++; break;
        default: break;
    }
}
static void nm_kind_dec(MT8NMGPU *gpu, uint32_t kind) {
    if (gpu.liveTotal) gpu.liveTotal--;
    switch (kind) {
        case MT8_NATIVE_RK_BUFFER: if (gpu.liveBuffers) gpu.liveBuffers--; break;
        case MT8_NATIVE_RK_TEXTURE: if (gpu.liveTextures) gpu.liveTextures--; break;
        case MT8_NATIVE_RK_TEXTURE_VIEW: if (gpu.liveTextureViews) gpu.liveTextureViews--; break;
        case MT8_NATIVE_RK_SAMPLER: if (gpu.liveSamplers) gpu.liveSamplers--; break;
        case MT8_NATIVE_RK_HEAP: if (gpu.liveHeaps) gpu.liveHeaps--; break;
        case MT8_NATIVE_RK_SHADER_LIBRARY: if (gpu.liveShaderLibraries) gpu.liveShaderLibraries--; break;
        case MT8_NATIVE_RK_COMPUTE_PIPELINE: if (gpu.liveComputePipelines) gpu.liveComputePipelines--; break;
        case MT8_NATIVE_RK_RENDER_PIPELINE: if (gpu.liveRenderPipelines) gpu.liveRenderPipelines--; break;
        case MT8_NATIVE_RK_ARGUMENT_TABLE: if (gpu.liveArgumentTables) gpu.liveArgumentTables--; break;
        case MT8_NATIVE_RK_TIMESTAMP_POOL: if (gpu.liveTimestampPools) gpu.liveTimestampPools--; break;
        case MT8_NATIVE_RK_FENCE: if (gpu.liveFences) gpu.liveFences--; break;
        case MT8_NATIVE_RK_COMMAND: if (gpu.liveCommands) gpu.liveCommands--; break;
        default: break;
    }
}
static uint64_t nm_register_object(MT8NMGPU *gpu, MT8NMResourceBase *obj, uint32_t kind,
                                   uint64_t bytes, NSString *label) {
    @synchronized (gpu) {
        if (!gpu.registry) gpu.registry = [NSMutableDictionary new];
        if (gpu.nextGeneration == 0) gpu.nextGeneration = 1;
        uint64_t gen = gpu.nextGeneration++;
        obj.ownerGPU = gpu;
        obj.generation = gen;
        obj.resourceKind = kind;
        obj.registeredBytes = bytes;
        obj.registryLabel = label ?: @"";
        gpu.registry[@(gen)] = obj;
        nm_kind_inc(gpu, kind);
        if (kind == MT8_NATIVE_RK_BUFFER) gpu.bufferBytesLive += bytes;
        else if (kind == MT8_NATIVE_RK_TEXTURE) gpu.textureBytesLive += bytes;
        else if (kind == MT8_NATIVE_RK_HEAP) gpu.heapBytesLive += bytes;
        return gen;
    }
}
static void nm_destroy_resource(MT8NMResourceBase *obj) {
    if (!obj) return;
    MT8NMGPU *gpu = obj.ownerGPU;
    if (!gpu) return;
    BOOL finalize = NO;
    @synchronized (gpu) {
        if (obj.destroyed) { gpu.rejectedInvalidHandles++; return; }
        obj.destroyed = YES;
        gpu.destroyPending++;
        if (obj.inflightCount == 0 && obj.childRefs == 0) finalize = YES;
    }
    if (finalize) [gpu finalizeRetire:obj];
}
static BOOL nm_validate_resource(MT8NMResourceBase *r, uint32_t kind, MT8NMGPU *gpu) {
    if (!r || !gpu) {
        if (gpu) { @synchronized (gpu) { gpu.rejectedInvalidHandles++; } }
        return NO;
    }
    BOOL ok = NO;
    @synchronized (gpu) {
        ok = (r.resourceKind == kind && r.generation != 0 && !r.destroyed && r.ownerGPU == gpu);
        if (!ok) gpu.rejectedInvalidHandles++;
    }
    return ok;
}

@implementation MT8NMGPU
- (instancetype)init {
    self = [super init];
    if (self) {
        _retireList = [NSMutableArray new];
        _registry = [NSMutableDictionary new];
        _nextGeneration = 1;
    }
    return self;
}
- (void)retainInflight:(id)object {
    @synchronized (self) {
        if ([object isKindOfClass:[MT8NMResourceBase class]]) ((MT8NMResourceBase *)object).inflightCount++;
    }
}
- (void)releaseInflightArray:(NSArray *)objects {
    NSMutableArray *finalize = [NSMutableArray array];
    @synchronized (self) {
        for (id object in objects) {
            if ([object isKindOfClass:[MT8NMResourceBase class]]) {
                MT8NMResourceBase *r = (MT8NMResourceBase *)object;
                if (r.inflightCount > 0) r.inflightCount--;
                if (r.destroyed && r.inflightCount == 0 && r.childRefs == 0 && r.generation) [finalize addObject:r];
            }
        }
    }
    for (MT8NMResourceBase *r in finalize) [self finalizeRetire:r];
}
- (void)finalizeRetire:(MT8NMResourceBase *)obj {
    if (!obj) return;
    MT8NMResourceBase *keep = obj;
    NSMutableArray *more = [NSMutableArray array];
    id<MTLAllocation> alloc = nil;
    BOOL removeRes = NO;
    BOOL hasMore = NO;
    @synchronized (self) {
        if (!keep.generation) return;
        if (keep.destroyed && (keep.inflightCount > 0 || keep.childRefs > 0)) return;
        [keep releaseOwnedResourceRefsUnderGPU:self finalizeList:more];
        if (more.count) hasMore = YES;
        if (keep.parentResource) {
            MT8NMResourceBase *parent = keep.parentResource;
            if (parent.resourceKind == MT8_NATIVE_RK_HEAP) {
                MT8NMHeap *hp = (MT8NMHeap *)parent;
                if (hp.usedBytes >= keep.registeredBytes) hp.usedBytes -= keep.registeredBytes;
            }
            if (parent.childRefs > 0) parent.childRefs--;
            keep.parentResource = nil;
            if (parent.destroyed && parent.inflightCount == 0 && parent.childRefs == 0 && parent.generation) {
                [more addObject:parent]; hasMore = YES;
            }
        }
        if (keep.resident) {
            removeRes = YES; alloc = keep.residencyAllocation; keep.resident = NO;
            if (alloc) [self.retireList addObject:alloc];
        }
        [self.registry removeObjectForKey:@(keep.generation)];
        nm_kind_dec(self, keep.resourceKind);
        if (keep.resourceKind == MT8_NATIVE_RK_BUFFER) self.bufferBytesLive -= keep.registeredBytes;
        else if (keep.resourceKind == MT8_NATIVE_RK_TEXTURE) self.textureBytesLive -= keep.registeredBytes;
        else if (keep.resourceKind == MT8_NATIVE_RK_HEAP) self.heapBytesLive -= keep.registeredBytes;
        keep.generation = 0;
        keep.resourceKind = 0;
        self.retiredTotal++;
        if (self.destroyPending > 0) self.destroyPending--;
    }
    if (removeRes && alloc) {
        [self.residency removeAllocation:alloc];
        [self.residency commit];
    }
    if (hasMore) for (MT8NMResourceBase *r in more) [self finalizeRetire:r];
}
- (void)reapResidency {
    NSArray *retired;
    @synchronized (self) {
        if (!self.retireList.count) return;
        retired = [self.retireList copy];
        [self.retireList removeAllObjects];
    }
    (void)retired;
}
@end

@interface MT8NMArgTable : MT8NMResourceBase
@property (nonatomic, strong) id<MTL4ArgumentTable> table;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic, strong) NSMutableArray *resources;
@property (nonatomic) uint32_t maxBuffers;
@property (nonatomic) uint32_t maxTextures;
@property (nonatomic) uint32_t maxSamplers;
@end
@implementation MT8NMArgTable
- (void)releaseOwnedResourceRefsUnderGPU:(MT8NMGPU *)gpu finalizeList:(NSMutableArray *)list {
    (void)gpu;
    for (id object in self.resources) {
        if (![object isKindOfClass:[MT8NMResourceBase class]]) continue;
        MT8NMResourceBase *r = (MT8NMResourceBase *)object;
        if (r.childRefs > 0) r.childRefs--;
        if (r.destroyed && r.inflightCount == 0 && r.childRefs == 0 && r.generation) [list addObject:r];
    }
    [self.resources removeAllObjects];
}
@end

@interface MT8NMLibrary : MT8NMResourceBase
@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NMLibrary
@end

@interface MT8NMComputePipe : MT8NMResourceBase
@property (nonatomic, strong) id<MTLComputePipelineState> state;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NMComputePipe
@end

@interface MT8NMRenderPipe : MT8NMResourceBase
@property (nonatomic, strong) id<MTLRenderPipelineState> state;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NMRenderPipe
@end

@interface MT8NMFence : MT8NMResourceBase
@property (nonatomic, strong) id<MTLSharedEvent> event;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic) uint64_t nextValue;
@end
@implementation MT8NMFence
@end

@interface MT8NMCommand : MT8NMResourceBase
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandBuffer> buffer;
@property (nonatomic, strong) MT8NMGPU *gpu;
@property (nonatomic, strong) NSMutableArray *inflight;
@property (nonatomic, strong) NSMutableArray *timestampPools;
@property (nonatomic, strong) NSMutableArray *keepalive;
@property (nonatomic) BOOL begun;
@property (nonatomic) BOOL committed;
@property (nonatomic) BOOL feedbackDone;
@property (nonatomic, strong) NSCondition *condition;
@property (nonatomic, strong) NSError *feedbackError;
@property (nonatomic) double gpuStart;
@property (nonatomic) double gpuEnd;
- (void)completeWithFeedback:(id<MTL4CommitFeedback>)feedback;
- (void)keep:(id)object;
- (void)trackResource:(id)object;
@end

@implementation MT8NMCommand
- (instancetype)init {
    self = [super init];
    if (self) {
        _inflight = [NSMutableArray new];
        _timestampPools = [NSMutableArray new];
        _keepalive = [NSMutableArray new];
        _condition = [NSCondition new];
    }
    return self;
}
- (void)keep:(id)object {
    if (!object) return;
    @synchronized (self) {
        if ([self.keepalive indexOfObjectIdenticalTo:object] == NSNotFound) [self.keepalive addObject:object];
    }
}
- (void)trackResource:(id)object {
    if (!object) return;
    @synchronized (self) {
        if ([self.inflight indexOfObjectIdenticalTo:object] == NSNotFound) {
            [self.inflight addObject:object];
            [self.gpu retainInflight:object];
        }
    }
}
- (void)completeWithFeedback:(id<MTL4CommitFeedback>)feedback {
    [self.gpu releaseInflightArray:self.inflight];
    [self.condition lock];
    self.feedbackDone = YES;
    self.feedbackError = feedback.error;
    self.gpuStart = feedback.GPUStartTime;
    self.gpuEnd = feedback.GPUEndTime;
    [self.condition broadcast];
    [self.condition unlock];
}
@end

@interface MT8NMComputeEncoder : NSObject
@property (nonatomic, strong) MT8NMCommand *command;
@property (nonatomic, strong) id<MTL4ComputeCommandEncoder> encoder;
@property (nonatomic) BOOL ended;
@end
@implementation MT8NMComputeEncoder
@end

@interface MT8NMRenderEncoder : NSObject
@property (nonatomic, strong) MT8NMCommand *command;
@property (nonatomic, strong) id<MTL4RenderCommandEncoder> encoder;
@property (nonatomic) uint32_t width;
@property (nonatomic) uint32_t height;
@property (nonatomic) BOOL ended;
@end
@implementation MT8NMRenderEncoder
@end

static MTLPixelFormat nm_pixel_format(MT8NativePixelFormat format) {
    switch (format) {
        case MT8_NATIVE_PF_RGBA8_UNORM: return MTLPixelFormatRGBA8Unorm;
        case MT8_NATIVE_PF_BGRA8_UNORM: return MTLPixelFormatBGRA8Unorm;
        case MT8_NATIVE_PF_RGBA16_FLOAT: return MTLPixelFormatRGBA16Float;
        case MT8_NATIVE_PF_R32_FLOAT: return MTLPixelFormatR32Float;
        case MT8_NATIVE_PF_R32_UINT: return MTLPixelFormatR32Uint;
        case MT8_NATIVE_PF_DEPTH32_FLOAT: return MTLPixelFormatDepth32Float;
    }
    return MTLPixelFormatInvalid;
}

static void nm_register_allocation(MT8NMGPU *gpu, id<MTLAllocation> allocation) {
    @synchronized (gpu) {
        [gpu.residency addAllocation:allocation];
        [gpu.residency commit];
    }
}

int mt8_native_gpu_create(MT8NativeGPU *out, char *name, size_t name_cap,
                          uint64_t *working_set, uint32_t *metal4,
                          char *err, size_t err_cap) {
    if (!out) return -1;
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { nm_set_error_c(err, err_cap, "no Metal device"); return -2; }
        BOOL supportsMetal4 = [device supportsFamily:MTLGPUFamilyMetal4];
        id<MTL4CommandQueue> queue = supportsMetal4 ? [device newMTL4CommandQueue] : nil;
        if (!queue) { nm_set_error_c(err, err_cap, "MTL4CommandQueue unavailable on this device"); return -3; }
        NSError *e = nil;
        id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        if (!residency) { nm_set_error(err, err_cap, "residency set: %s", e.localizedDescription.UTF8String ?: "error"); return -4; }
        [queue addResidencySet:residency];
        [residency commit];
        MT8NMGPU *gpu = [MT8NMGPU new];
        gpu.device = device;
        gpu.queue = queue;
        gpu.residency = residency;
        if (name && name_cap) snprintf(name, name_cap, "%s", device.name.UTF8String ?: "Metal device");
        if (working_set) *working_set = device.recommendedMaxWorkingSetSize;
        if (metal4) *metal4 = supportsMetal4 ? 1u : 0u;
        *out = (__bridge_retained void *)gpu;
        return 0;
    }
}

void mt8_native_gpu_destroy(MT8NativeGPU handle) {
    if (!handle) return;
    MT8NMGPU *gpu = (__bridge_transfer MT8NMGPU *)handle;
    @autoreleasepool {
        @synchronized (gpu) {
            [gpu.queue removeResidencySet:gpu.residency];
            [gpu.residency commit];
        }
        gpu.queue = nil;
        gpu.residency = nil;
        gpu.device = nil;
    }
}

int mt8_native_buffer_create(MT8NativeGPU gpu_handle, uint64_t length,
                             MT8NativeStorage storage, const void *initial_bytes,
                             const char *label, MT8NativeBuffer *out,
                             char *err, size_t err_cap) {
    if (!gpu_handle || !out || !length) { nm_set_error_c(err, err_cap, "invalid buffer create arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        MTLResourceOptions options = storage == MT8_NATIVE_STORAGE_SHARED
            ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        id<MTLBuffer> mtl = [gpu.device newBufferWithLength:(NSUInteger)length options:options];
        if (!mtl) { nm_set_error_c(err, err_cap, "Metal buffer allocation failed"); return -2; }
        if (initial_bytes && storage == MT8_NATIVE_STORAGE_SHARED)
            memcpy(mtl.contents, initial_bytes, (size_t)length);
        if (label && *label) mtl.label = @(label);
        MT8NMBuffer *b = [MT8NMBuffer new];
        b.mtl = mtl;
        b.gpu = gpu;
        b.length = length;
        b.storage = storage;
        b.label = label ? [NSString stringWithUTF8String:label] : @"";
        b.resident = YES;
        b.residencyAllocation = mtl;
        nm_register_allocation(gpu, mtl);
        nm_register_object(gpu, b, MT8_NATIVE_RK_BUFFER, length, b.label);
        *out = (__bridge_retained void *)b;
        return 0;
    }
}

void mt8_native_buffer_destroy(MT8NativeBuffer handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMBuffer *b = (__bridge_transfer MT8NMBuffer *)handle;
        nm_destroy_resource(b);
    }
}

uint64_t mt8_native_buffer_length(MT8NativeBuffer handle) {
    return handle ? ((__bridge MT8NMBuffer *)handle).length : 0;
}
uint64_t mt8_native_buffer_gpu_address(MT8NativeBuffer handle) {
    return handle ? ((__bridge MT8NMBuffer *)handle).mtl.gpuAddress : 0;
}
void *mt8_native_buffer_contents(MT8NativeBuffer handle) {
    if (!handle) return NULL;
    MT8NMBuffer *b = (__bridge MT8NMBuffer *)handle;
    return b.storage == MT8_NATIVE_STORAGE_SHARED ? b.mtl.contents : NULL;
}

int mt8_native_texture_create_2d(MT8NativeGPU gpu_handle, uint32_t width, uint32_t height,
                                 uint32_t mipmaps, MT8NativePixelFormat format,
                                 uint32_t usage, MT8NativeStorage storage,
                                 const char *label, MT8NativeTexture *out,
                                 char *err, size_t err_cap) {
    if (!gpu_handle || !out || !width || !height) { nm_set_error_c(err, err_cap, "invalid texture create arguments"); return -1; }
    *out = NULL;
    MTLPixelFormat pixel_format = nm_pixel_format(format);
    if (pixel_format == MTLPixelFormatInvalid) { nm_set_error_c(err, err_cap, "unsupported pixel format"); return -2; }
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_format
                                                                                               width:width height:height
                                                                                           mipmapped:(mipmaps > 1)];
        descriptor.mipmapLevelCount = mipmaps ? mipmaps : 1;
        descriptor.storageMode = storage == MT8_NATIVE_STORAGE_SHARED ? MTLStorageModeShared : MTLStorageModePrivate;
        MTLTextureUsage u = MTLTextureUsageUnknown;
        if (usage & MT8_NATIVE_USAGE_SHADER_READ) u |= MTLTextureUsageShaderRead;
        if (usage & MT8_NATIVE_USAGE_SHADER_WRITE) u |= MTLTextureUsageShaderWrite;
        if (usage & MT8_NATIVE_USAGE_RENDER_TARGET) u |= MTLTextureUsageRenderTarget;
        descriptor.usage = u;
        id<MTLTexture> mtl = [gpu.device newTextureWithDescriptor:descriptor];
        if (!mtl) { nm_set_error_c(err, err_cap, "Metal texture allocation failed"); return -3; }
        if (label && *label) mtl.label = @(label);
        MT8NMTexture *t = [MT8NMTexture new];
        t.mtl = mtl;
        t.gpu = gpu;
        t.width = width;
        t.height = height;
        t.mipmaps = mipmaps ? mipmaps : 1;
        t.format = format;
        t.label = label ? [NSString stringWithUTF8String:label] : @"";
        t.resident = YES;
        t.residencyAllocation = mtl;
        nm_register_allocation(gpu, mtl);
        uint64_t estimate = (uint64_t)width * (uint64_t)height * 4ull * (uint64_t)(mipmaps ? mipmaps : 1);
        nm_register_object(gpu, t, MT8_NATIVE_RK_TEXTURE, estimate, t.label);
        *out = (__bridge_retained void *)t;
        return 0;
    }
}

void mt8_native_texture_destroy(MT8NativeTexture handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMTexture *t = (__bridge_transfer MT8NMTexture *)handle;
        nm_destroy_resource(t);
    }
}
uint32_t mt8_native_texture_width(MT8NativeTexture handle) { return handle ? ((__bridge MT8NMTexture *)handle).width : 0; }
uint32_t mt8_native_texture_height(MT8NativeTexture handle) { return handle ? ((__bridge MT8NMTexture *)handle).height : 0; }
uint32_t mt8_native_texture_pixel_format(MT8NativeTexture handle) { return handle ? (uint32_t)((__bridge MT8NMTexture *)handle).format : 0; }

int mt8_native_shader_library_from_source(MT8NativeGPU gpu_handle, const char *msl,
                                          MT8NativeShaderLibrary *out,
                                          char *err, size_t err_cap) {
    if (!gpu_handle || !msl || !out) { nm_set_error_c(err, err_cap, "invalid shader source arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        NSError *e = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> library = [gpu.device newLibraryWithSource:[NSString stringWithUTF8String:msl]
                                                           options:options error:&e];
        if (!library) { nm_set_error(err, err_cap, "shader source compile: %s", e.localizedDescription.UTF8String ?: "error"); return -2; }
        MT8NMLibrary *l = [MT8NMLibrary new];
        l.library = library;
        l.gpu = gpu;
        l.label = @"msl-source";
        nm_register_object(gpu, l, MT8_NATIVE_RK_SHADER_LIBRARY, 0, l.label);
        *out = (__bridge_retained void *)l;
        return 0;
    }
}

int mt8_native_shader_library_from_file(MT8NativeGPU gpu_handle, const char *metallib_path,
                                        MT8NativeShaderLibrary *out,
                                        char *err, size_t err_cap) {
    if (!gpu_handle || !metallib_path || !*metallib_path || !out) {
        nm_set_error_c(err, err_cap, "invalid metallib arguments"); return -1;
    }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:@(metallib_path)];
        NSError *e = nil;
        id<MTLLibrary> library = [gpu.device newLibraryWithURL:url error:&e];
        if (!library) { nm_set_error(err, err_cap, "metallib load: %s", e.localizedDescription.UTF8String ?: "error"); return -2; }
        MT8NMLibrary *l = [MT8NMLibrary new];
        l.library = library;
        l.gpu = gpu;
        l.label = [NSString stringWithUTF8String:metallib_path];
        nm_register_object(gpu, l, MT8_NATIVE_RK_SHADER_LIBRARY, 0, l.label);
        *out = (__bridge_retained void *)l;
        return 0;
    }
}

void mt8_native_shader_library_destroy(MT8NativeShaderLibrary handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMLibrary *l = (__bridge_transfer MT8NMLibrary *)handle;
        nm_destroy_resource(l);
    }
}

int mt8_native_compute_pipeline_create(MT8NativeShaderLibrary library_handle,
                                       const char *function_name, const char *label,
                                       MT8NativeComputePipeline *out,
                                       char *err, size_t err_cap) {
    if (!library_handle || !function_name || !out) { nm_set_error_c(err, err_cap, "invalid compute pipeline arguments"); return -1; }
    *out = NULL;
    @autoreleasepool {
        MT8NMLibrary *library = (__bridge MT8NMLibrary *)library_handle;
        id<MTLFunction> function = [library.library newFunctionWithName:@(function_name)];
        if (!function) { nm_set_error(err, err_cap, "missing compute function %s", function_name); return -2; }
        NSError *e = nil;
        id<MTLComputePipelineState> state = [library.gpu.device newComputePipelineStateWithFunction:function error:&e];
        if (!state) { nm_set_error(err, err_cap, "compute pipeline: %s", e.localizedDescription.UTF8String ?: "error"); return -3; }
        MT8NMComputePipe *p = [MT8NMComputePipe new];
        p.state = state;
        p.label = label ? [NSString stringWithUTF8String:label] : @"";
        nm_register_object(library.gpu, p, MT8_NATIVE_RK_COMPUTE_PIPELINE, 0, p.label);
        *out = (__bridge_retained void *)p;
        return 0;
    }
}

void mt8_native_compute_pipeline_destroy(MT8NativeComputePipeline handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMComputePipe *p = (__bridge_transfer MT8NMComputePipe *)handle;
        nm_destroy_resource(p);
    }
}

int mt8_native_render_pipeline_create(MT8NativeShaderLibrary library_handle,
                                      const char *vertex_function,
                                      const char *fragment_function,
                                      MT8NativePixelFormat color_format,
                                      const char *label,
                                      MT8NativeRenderPipeline *out,
                                      char *err, size_t err_cap) {
    if (!library_handle || !vertex_function || !fragment_function || !out) {
        nm_set_error_c(err, err_cap, "invalid render pipeline arguments"); return -1;
    }
    *out = NULL;
    @autoreleasepool {
        MT8NMLibrary *library = (__bridge MT8NMLibrary *)library_handle;
        id<MTLFunction> vs = [library.library newFunctionWithName:@(vertex_function)];
        id<MTLFunction> fs = [library.library newFunctionWithName:@(fragment_function)];
        if (!vs || !fs) { nm_set_error_c(err, err_cap, "missing render pipeline function"); return -2; }
        MTLRenderPipelineDescriptor *descriptor = [MTLRenderPipelineDescriptor new];
        descriptor.vertexFunction = vs;
        descriptor.fragmentFunction = fs;
        descriptor.colorAttachments[0].pixelFormat = nm_pixel_format(color_format);
        descriptor.rasterSampleCount = 1;
        NSError *e = nil;
        id<MTLRenderPipelineState> state = [library.gpu.device newRenderPipelineStateWithDescriptor:descriptor error:&e];
        if (!state) { nm_set_error(err, err_cap, "render pipeline: %s", e.localizedDescription.UTF8String ?: "error"); return -3; }
        MT8NMRenderPipe *p = [MT8NMRenderPipe new];
        p.state = state;
        p.label = label ? [NSString stringWithUTF8String:label] : @"";
        nm_register_object(library.gpu, p, MT8_NATIVE_RK_RENDER_PIPELINE, 0, p.label);
        *out = (__bridge_retained void *)p;
        return 0;
    }
}

void mt8_native_render_pipeline_destroy(MT8NativeRenderPipeline handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMRenderPipe *p = (__bridge_transfer MT8NMRenderPipe *)handle;
        nm_destroy_resource(p);
    }
}

int mt8_native_argtable_create(MT8NativeGPU gpu_handle, uint32_t max_buffers,
                               uint32_t max_textures, uint32_t max_samplers,
                               MT8NativeArgumentTable *out, char *err, size_t err_cap) {
    if (!gpu_handle || !out || max_buffers > 31 || max_textures > 128 || max_samplers > 16) {
        nm_set_error_c(err, err_cap, "invalid argument table sizes"); return -1;
    }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        MTL4ArgumentTableDescriptor *descriptor = [MTL4ArgumentTableDescriptor new];
        descriptor.maxBufferBindCount = max_buffers;
        descriptor.maxTextureBindCount = max_textures;
        descriptor.maxSamplerStateBindCount = max_samplers;
        descriptor.initializeBindings = YES;
        NSError *e = nil;
        id<MTL4ArgumentTable> table = [gpu.device newArgumentTableWithDescriptor:descriptor error:&e];
        if (!table) { nm_set_error(err, err_cap, "argument table: %s", e.localizedDescription.UTF8String ?: "error"); return -2; }
        MT8NMArgTable *t = [MT8NMArgTable new];
        t.table = table;
        t.gpu = gpu;
        t.resources = [NSMutableArray new];
        t.maxBuffers = max_buffers;
        t.maxTextures = max_textures;
        t.maxSamplers = max_samplers;
        nm_register_object(gpu, t, MT8_NATIVE_RK_ARGUMENT_TABLE, 0, @"argtable");
        *out = (__bridge_retained void *)t;
        return 0;
    }
}

void mt8_native_argtable_destroy(MT8NativeArgumentTable handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMArgTable *t = (__bridge_transfer MT8NMArgTable *)handle;
        nm_destroy_resource(t);
    }
}

static void nm_table_add_resource(MT8NMArgTable *table, MT8NMResourceBase *res) {
    MT8NMGPU *gpu = table.gpu;
    @synchronized (gpu) {
        if ([table.resources indexOfObjectIdenticalTo:res] == NSNotFound) {
            [table.resources addObject:res];
            res.childRefs++;
        }
    }
}
int mt8_native_argtable_set_buffer(MT8NativeArgumentTable table_handle, uint32_t index,
                                   MT8NativeBuffer buffer_handle, uint64_t offset) {
    if (!table_handle || !buffer_handle) return -1;
    MT8NMArgTable *table = (__bridge MT8NMArgTable *)table_handle;
    MT8NMBuffer *buffer = (__bridge MT8NMBuffer *)buffer_handle;
    if (!nm_validate_resource(table, MT8_NATIVE_RK_ARGUMENT_TABLE, table.gpu)) return -3;
    if (!nm_validate_resource(buffer, MT8_NATIVE_RK_BUFFER, table.gpu)) return -4;
    if (index >= table.maxBuffers || offset > buffer.length) return -2;
    nm_table_add_resource(table, buffer);
    table.gpu.bindUpdates++;
    [table.table setAddress:buffer.mtl.gpuAddress + offset atIndex:index];
    return 0;
}
int mt8_native_argtable_set_texture(MT8NativeArgumentTable table_handle, uint32_t index,
                                    MT8NativeTexture texture_handle) {
    if (!table_handle || !texture_handle) return -1;
    MT8NMArgTable *table = (__bridge MT8NMArgTable *)table_handle;
    MT8NMTexture *texture = (__bridge MT8NMTexture *)texture_handle;
    if (!nm_validate_resource(table, MT8_NATIVE_RK_ARGUMENT_TABLE, table.gpu)) return -3;
    if (!nm_validate_resource(texture, MT8_NATIVE_RK_TEXTURE, table.gpu)) return -4;
    if (index >= table.maxTextures) return -2;
    nm_table_add_resource(table, texture);
    table.gpu.bindUpdates++;
    [table.table setTexture:texture.mtl.gpuResourceID atIndex:index];
    return 0;
}

int mt8_native_fence_create(MT8NativeGPU gpu_handle, MT8NativeFence *out,
                            char *err, size_t err_cap) {
    if (!gpu_handle || !out) { nm_set_error_c(err, err_cap, "invalid fence arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        id<MTLSharedEvent> event = [gpu.device newSharedEvent];
        if (!event) { nm_set_error_c(err, err_cap, "shared event unavailable"); return -2; }
        MT8NMFence *fence = [MT8NMFence new];
        fence.event = event;
        fence.gpu = gpu;
        nm_register_object(gpu, fence, MT8_NATIVE_RK_FENCE, 0, @"fence");
        *out = (__bridge_retained void *)fence;
        return 0;
    }
}

void mt8_native_fence_destroy(MT8NativeFence handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMFence *f = (__bridge_transfer MT8NMFence *)handle;
        nm_destroy_resource(f);
    }
}

int mt8_native_fence_wait(MT8NativeFence handle, uint64_t value, uint64_t timeout_ms) {
    if (!handle) return -1;
    MT8NMFence *fence = (__bridge MT8NMFence *)handle;
    BOOL ok = [fence.event waitUntilSignaledValue:value timeoutMS:timeout_ms];
    if (ok) [fence.gpu reapResidency];
    return ok ? 0 : -2;
}

int mt8_native_cmd_create(MT8NativeGPU gpu_handle, MT8NativeCommand *out,
                          char *err, size_t err_cap) {
    if (!gpu_handle || !out) { nm_set_error_c(err, err_cap, "invalid command arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        id<MTL4CommandAllocator> allocator = [gpu.device newCommandAllocator];
        id<MTL4CommandBuffer> buffer = [gpu.device newCommandBuffer];
        if (!allocator || !buffer) { nm_set_error_c(err, err_cap, "command allocator/buffer unavailable"); return -2; }
        MT8NMCommand *cmd = [MT8NMCommand new];
        cmd.allocator = allocator;
        cmd.buffer = buffer;
        cmd.gpu = gpu;
        nm_register_object(gpu, cmd, MT8_NATIVE_RK_COMMAND, 0, @"command");
        *out = (__bridge_retained void *)cmd;
        return 0;
    }
}

int mt8_native_cmd_begin(MT8NativeCommand handle, char *err, size_t err_cap) {
    if (!handle) { nm_set_error_c(err, err_cap, "null command"); return -1; }
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)handle;
    if (cmd.begun || cmd.committed) { nm_set_error_c(err, err_cap, "command already begun/committed"); return -2; }
    @autoreleasepool {
        [cmd.buffer beginCommandBufferWithAllocator:cmd.allocator];
        cmd.begun = YES;
    }
    return 0;
}

static void nm_track_table(MT8NMCommand *cmd, MT8NMArgTable *table) {
    [cmd keep:table];
    NSArray *resources;
    @synchronized (table) { resources = [table.resources copy]; }
    for (id resource in resources) [cmd trackResource:resource];
}

int mt8_native_cmd_commit(MT8NativeCommand handle, MT8NativeFence fence_handle,
                          uint64_t *out_fence_value, char *err, size_t err_cap) {
    if (!handle) { nm_set_error_c(err, err_cap, "null command"); return -1; }
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)handle;
    if (!cmd.begun || cmd.committed) { nm_set_error_c(err, err_cap, "command not open or already committed"); return -2; }
    @autoreleasepool {
        [cmd.buffer endCommandBuffer];
        cmd.committed = YES;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        MT8NMCommand *keep = cmd;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            [keep completeWithFeedback:feedback];
        }];
        id<MTL4CommandBuffer> buffers[] = { cmd.buffer };
        [cmd.gpu.queue commit:buffers count:1 options:options];
        @synchronized (cmd.gpu) { cmd.gpu.committedCommands++; }
        if (fence_handle) {
            MT8NMFence *fence = (__bridge MT8NMFence *)fence_handle;
            uint64_t value;
            @synchronized (fence) {
                value = ++fence.nextValue;
                [cmd.gpu.queue signalEvent:fence.event value:value];
            }
            if (out_fence_value) *out_fence_value = value;
            NSArray *pools = nil;
            @synchronized (cmd) { pools = [cmd.timestampPools copy]; }
            for (MT8NMTimestampPool *pool in pools) {
                pool.lastFence = fence;
                pool.lastFenceValue = value;
                pool.hasFence = YES;
            }
        }
    }
    return 0;
}

int mt8_native_cmd_wait_feedback(MT8NativeCommand handle, uint64_t timeout_ms) {
    if (!handle) return -1;
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)handle;
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:(double)timeout_ms / 1000.0];
    [cmd.condition lock];
    while (!cmd.feedbackDone) {
        if (![cmd.condition waitUntilDate:deadline]) { [cmd.condition unlock]; return -2; }
    }
    NSError *feedbackError = cmd.feedbackError;
    [cmd.condition unlock];
    [cmd.gpu reapResidency];
    return feedbackError ? -3 : 0;
}

void mt8_native_cmd_destroy(MT8NativeCommand handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NMCommand *cmd = (__bridge_transfer MT8NMCommand *)handle;
        nm_destroy_resource(cmd);
        cmd.allocator = nil;
        cmd.buffer = nil;
        cmd.gpu = nil;
    }
}

int mt8_native_compute_begin(MT8NativeCommand cmd_handle, MT8NativeComputeEncoder *out,
                             char *err, size_t err_cap) {
    if (!cmd_handle || !out) { nm_set_error_c(err, err_cap, "invalid compute begin"); return -1; }
    *out = NULL;
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)cmd_handle;
    if (!cmd.begun || cmd.committed) { nm_set_error_c(err, err_cap, "command not open"); return -2; }
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> encoder = [cmd.buffer computeCommandEncoder];
        if (!encoder) { nm_set_error_c(err, err_cap, "compute encoder unavailable"); return -3; }
        MT8NMComputeEncoder *w = [MT8NMComputeEncoder new];
        w.command = cmd;
        w.encoder = encoder;
        *out = (__bridge_retained void *)w;
        return 0;
    }
}

int mt8_native_compute_set_pipeline(MT8NativeComputeEncoder handle, MT8NativeComputePipeline pipe_handle) {
    if (!handle || !pipe_handle) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    MT8NMComputePipe *pipe = (__bridge MT8NMComputePipe *)pipe_handle;
    [w.command keep:pipe];
    [w.command trackResource:pipe];
    [w.encoder setComputePipelineState:pipe.state];
    return 0;
}

int mt8_native_compute_set_args(MT8NativeComputeEncoder handle, MT8NativeArgumentTable table_handle) {
    if (!handle || !table_handle) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    MT8NMArgTable *table = (__bridge MT8NMArgTable *)table_handle;
    [w.command trackResource:table];
    nm_track_table(w.command, table);
    [w.encoder setArgumentTable:table.table];
    return 0;
}

int mt8_native_compute_dispatch(MT8NativeComputeEncoder handle,
                                uint32_t threads_x, uint32_t threads_y, uint32_t threads_z,
                                uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    if (!handle || !threads_x || !threads_y || !threads_z || !tg_x || !tg_y || !tg_z) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    [w.encoder dispatchThreads:MTLSizeMake(threads_x, threads_y, threads_z)
          threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    return 0;
}

int mt8_native_compute_dispatch_indirect(MT8NativeComputeEncoder handle,
                                         MT8NativeBuffer args_handle, uint64_t offset,
                                         uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
    if (!handle || !args_handle || (offset & 3) || !tg_x || !tg_y || !tg_z) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    MT8NMBuffer *args = (__bridge MT8NMBuffer *)args_handle;
    if (offset + 12 > args.length) return -3;
    [w.command trackResource:args];
    [w.encoder dispatchThreadgroupsWithIndirectBuffer:args.mtl.gpuAddress + offset
                                threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    return 0;
}

int mt8_native_compute_barrier(MT8NativeComputeEncoder handle) {
    if (!handle) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    [w.encoder barrierAfterEncoderStages:(MTLStageDispatch | MTLStageBlit)
                     beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)
                       visibilityOptions:MTL4VisibilityOptionDevice];
    return 0;
}

int mt8_native_compute_copy_texture_to_buffer(MT8NativeComputeEncoder handle,
                                              MT8NativeTexture texture_handle,
                                              MT8NativeBuffer buffer_handle,
                                              uint64_t offset, uint32_t bytes_per_row) {
    if (!handle || !texture_handle || !buffer_handle || bytes_per_row == 0) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    MT8NMTexture *texture = (__bridge MT8NMTexture *)texture_handle;
    MT8NMBuffer *buffer = (__bridge MT8NMBuffer *)buffer_handle;
    uint64_t needed = offset + (uint64_t)bytes_per_row * texture.height;
    if (needed > buffer.length) return -3;
    [w.command trackResource:texture];
    [w.command trackResource:buffer];
    [w.encoder barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                            beforeStages:MTLStageBlit
                      visibilityOptions:MTL4VisibilityOptionDevice];
    [w.encoder barrierAfterEncoderStages:(MTLStageDispatch | MTLStageBlit)
                     beforeEncoderStages:MTLStageBlit
                       visibilityOptions:MTL4VisibilityOptionDevice];
    [w.encoder copyFromTexture:texture.mtl
                   sourceSlice:0 sourceLevel:0
                  sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                      toBuffer:buffer.mtl
             destinationOffset:(NSUInteger)offset
        destinationBytesPerRow:(NSUInteger)bytes_per_row
      destinationBytesPerImage:(NSUInteger)bytes_per_row * texture.height];
    return 0;
}

int mt8_native_compute_end(MT8NativeComputeEncoder handle) {
    if (!handle) return -1;
    @autoreleasepool {
        MT8NMComputeEncoder *w = (__bridge_transfer MT8NMComputeEncoder *)handle;
        if (!w.ended) { [w.encoder endEncoding]; w.ended = YES; }
        w.encoder = nil;
        w.command = nil;
    }
    return 0;
}

int mt8_native_render_begin(MT8NativeCommand cmd_handle, MT8NativeTexture color_handle,
                            bool clear, const float clear_rgba[4],
                            MT8NativeRenderEncoder *out, char *err, size_t err_cap) {
    if (!cmd_handle || !color_handle || !out) { nm_set_error_c(err, err_cap, "invalid render begin"); return -1; }
    *out = NULL;
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)cmd_handle;
    MT8NMTexture *color = (__bridge MT8NMTexture *)color_handle;
    if (!cmd.begun || cmd.committed) { nm_set_error_c(err, err_cap, "command not open"); return -2; }
    @autoreleasepool {
        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        MTLRenderPassColorAttachmentDescriptor *attachment = pass.colorAttachments[0];
        attachment.texture = color.mtl;
        attachment.loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
        attachment.storeAction = MTLStoreActionStore;
        if (clear) {
            float r = clear_rgba ? clear_rgba[0] : 0, g = clear_rgba ? clear_rgba[1] : 0;
            float b = clear_rgba ? clear_rgba[2] : 0, a = clear_rgba ? clear_rgba[3] : 1;
            attachment.clearColor = MTLClearColorMake(r, g, b, a);
        }
        pass.renderTargetWidth = color.width;
        pass.renderTargetHeight = color.height;
        pass.defaultRasterSampleCount = 1;
        id<MTL4RenderCommandEncoder> encoder = [cmd.buffer renderCommandEncoderWithDescriptor:pass];
        if (!encoder) { nm_set_error_c(err, err_cap, "render encoder unavailable"); return -3; }
        [encoder setViewport:(MTLViewport){0, 0, (double)color.width, (double)color.height, 0, 1}];
        [encoder setScissorRect:(MTLScissorRect){0, 0, color.width, color.height}];
        MT8NMRenderEncoder *w = [MT8NMRenderEncoder new];
        w.command = cmd;
        w.encoder = encoder;
        w.width = color.width;
        w.height = color.height;
        [cmd trackResource:color];
        *out = (__bridge_retained void *)w;
        return 0;
    }
}

int mt8_native_render_set_pipeline(MT8NativeRenderEncoder handle, MT8NativeRenderPipeline pipe_handle) {
    if (!handle || !pipe_handle) return -1;
    MT8NMRenderEncoder *w = (__bridge MT8NMRenderEncoder *)handle;
    if (w.ended) return -2;
    MT8NMRenderPipe *pipe = (__bridge MT8NMRenderPipe *)pipe_handle;
    [w.command keep:pipe];
    [w.command trackResource:pipe];
    [w.encoder setRenderPipelineState:pipe.state];
    return 0;
}

int mt8_native_render_set_args(MT8NativeRenderEncoder handle, MT8NativeArgumentTable table_handle, uint32_t stage_mask) {
    if (!handle || !table_handle || !stage_mask) return -1;
    MT8NMRenderEncoder *w = (__bridge MT8NMRenderEncoder *)handle;
    if (w.ended) return -2;
    MT8NMArgTable *table = (__bridge MT8NMArgTable *)table_handle;
    MTLRenderStages stages = 0;
    if (stage_mask & MT8_NATIVE_RENDER_STAGE_VERTEX) stages |= MTLRenderStageVertex;
    if (stage_mask & MT8_NATIVE_RENDER_STAGE_FRAGMENT) stages |= MTLRenderStageFragment;
    [w.command trackResource:table];
    nm_track_table(w.command, table);
    [w.encoder setArgumentTable:table.table atStages:stages];
    return 0;
}

int mt8_native_render_set_viewport(MT8NativeRenderEncoder handle, double x, double y, double w, double h) {
    if (!handle) return -1;
    MT8NMRenderEncoder *r = (__bridge MT8NMRenderEncoder *)handle;
    if (r.ended) return -2;
    [r.encoder setViewport:(MTLViewport){x, y, w, h, 0, 1}];
    return 0;
}

int mt8_native_render_set_scissor(MT8NativeRenderEncoder handle, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (!handle) return -1;
    MT8NMRenderEncoder *r = (__bridge MT8NMRenderEncoder *)handle;
    if (r.ended) return -2;
    [r.encoder setScissorRect:(MTLScissorRect){x, y, w, h}];
    return 0;
}

int mt8_native_render_draw(MT8NativeRenderEncoder handle, uint32_t vertex_start,
                           uint32_t vertex_count, uint32_t instance_count) {
    if (!handle || !vertex_count || !instance_count) return -1;
    MT8NMRenderEncoder *r = (__bridge MT8NMRenderEncoder *)handle;
    if (r.ended) return -2;
    [r.encoder drawPrimitives:MTLPrimitiveTypeTriangle
                  vertexStart:vertex_start vertexCount:vertex_count instanceCount:instance_count];
    return 0;
}

int mt8_native_render_end(MT8NativeRenderEncoder handle) {
    if (!handle) return -1;
    @autoreleasepool {
        MT8NMRenderEncoder *r = (__bridge_transfer MT8NMRenderEncoder *)handle;
        if (!r.ended) { [r.encoder endEncoding]; r.ended = YES; }
        r.encoder = nil;
        r.command = nil;
    }
    return 0;
}


/* ---------------- V14A166 native resource lifecycle, registry, GPU timestamps ---------------- */

int mt8_native_heap_create(MT8NativeGPU gpu_handle, uint64_t size, MT8NativeStorage storage,
                           const char *label, MT8NativeHeap *out, char *err, size_t err_cap) {
    if (!gpu_handle || !out || !size) { nm_set_error_c(err, err_cap, "invalid heap create arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        MTLHeapDescriptor *descriptor = [MTLHeapDescriptor new];
        descriptor.size = (NSUInteger)size;
        descriptor.storageMode = storage == MT8_NATIVE_STORAGE_SHARED ? MTLStorageModeShared : MTLStorageModePrivate;
        descriptor.type = MTLHeapTypeAutomatic;
        id<MTLHeap> heap = [gpu.device newHeapWithDescriptor:descriptor];
        if (!heap) { nm_set_error_c(err, err_cap, "Metal heap allocation failed"); return -2; }
        if (label && *label) heap.label = @(label);
        MT8NMHeap *h = [MT8NMHeap new];
        h.heap = heap;
        h.gpu = gpu;
        h.size = size;
        h.storage = storage;
        h.usedBytes = 0;
        nm_register_object(gpu, h, MT8_NATIVE_RK_HEAP, size, label ? @(label) : @"heap");
        *out = (__bridge_retained void *)h;
        return 0;
    }
}
void mt8_native_heap_destroy(MT8NativeHeap handle) {
    if (!handle) return;
    @autoreleasepool { MT8NMHeap *h = (__bridge_transfer MT8NMHeap *)handle; nm_destroy_resource(h); }
}
uint64_t mt8_native_heap_size(MT8NativeHeap handle) { return handle ? ((__bridge MT8NMHeap *)handle).size : 0; }
uint64_t mt8_native_heap_used_bytes(MT8NativeHeap handle) { return handle ? ((__bridge MT8NMHeap *)handle).usedBytes : 0; }

static BOOL nm_attach_heap_child(MT8NMHeap *heap, MT8NMResourceBase *child) {
    MT8NMGPU *gpu = heap.gpu;
    if (!gpu) return NO;
    @synchronized (gpu) {
        if (heap.destroyed || heap.generation == 0) {
            gpu.rejectedInvalidHandles++;
            return NO;
        }
        heap.childRefs++;
        heap.usedBytes += child.registeredBytes;
        child.parentResource = heap;
    }
    return YES;
}

int mt8_native_buffer_create_from_heap(MT8NativeHeap heap_handle, uint64_t length,
                                       const void *initial_bytes, const char *label,
                                       MT8NativeBuffer *out, char *err, size_t err_cap) {
    if (!heap_handle || !out || !length) { nm_set_error_c(err, err_cap, "invalid heap buffer arguments"); return -1; }
    *out = NULL;
    MT8NMHeap *heap = (__bridge MT8NMHeap *)heap_handle;
    if (!nm_validate_resource(heap, MT8_NATIVE_RK_HEAP, heap.gpu)) { nm_set_error_c(err, err_cap, "invalid/destroyed heap handle"); return -2; }
    MT8NMGPU *gpu = heap.gpu;
    @autoreleasepool {
        MTLResourceOptions options = heap.storage == MT8_NATIVE_STORAGE_SHARED
            ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        id<MTLBuffer> mtl = [heap.heap newBufferWithLength:(NSUInteger)length options:options];
        if (!mtl) { nm_set_error_c(err, err_cap, "heap Metal buffer allocation failed"); return -3; }
        if (initial_bytes && heap.storage == MT8_NATIVE_STORAGE_SHARED) memcpy(mtl.contents, initial_bytes, (size_t)length);
        if (label && *label) mtl.label = @(label);
        MT8NMBuffer *b = [MT8NMBuffer new];
        b.mtl = mtl; b.gpu = gpu; b.length = length; b.storage = heap.storage;
        b.label = label ? [NSString stringWithUTF8String:label] : @"";
        b.resident = YES; b.residencyAllocation = mtl;
        nm_register_allocation(gpu, mtl);
        nm_register_object(gpu, b, MT8_NATIVE_RK_BUFFER, length, b.label);
        if (!nm_attach_heap_child(heap, b)) { nm_destroy_resource(b); nm_set_error_c(err, err_cap, "heap unavailable"); return -4; }
        *out = (__bridge_retained void *)b;
        return 0;
    }
}

int mt8_native_texture_create_2d_from_heap(MT8NativeHeap heap_handle, uint32_t width, uint32_t height,
                                           uint32_t mipmaps, MT8NativePixelFormat format,
                                           uint32_t usage, const char *label,
                                           MT8NativeTexture *out, char *err, size_t err_cap) {
    if (!heap_handle || !out || !width || !height) { nm_set_error_c(err, err_cap, "invalid heap texture arguments"); return -1; }
    *out = NULL;
    MTLPixelFormat pixel_format = nm_pixel_format(format);
    if (pixel_format == MTLPixelFormatInvalid) { nm_set_error_c(err, err_cap, "unsupported pixel format"); return -2; }
    MT8NMHeap *heap = (__bridge MT8NMHeap *)heap_handle;
    if (!nm_validate_resource(heap, MT8_NATIVE_RK_HEAP, heap.gpu)) { nm_set_error_c(err, err_cap, "invalid/destroyed heap handle"); return -2; }
    MT8NMGPU *gpu = heap.gpu;
    @autoreleasepool {
        MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_format
                                                                                               width:width height:height
                                                                                           mipmapped:(mipmaps > 1)];
        descriptor.mipmapLevelCount = mipmaps ? mipmaps : 1;
        descriptor.storageMode = heap.storage == MT8_NATIVE_STORAGE_SHARED ? MTLStorageModeShared : MTLStorageModePrivate;
        MTLTextureUsage u = MTLTextureUsageUnknown;
        if (usage & MT8_NATIVE_USAGE_SHADER_READ) u |= MTLTextureUsageShaderRead;
        if (usage & MT8_NATIVE_USAGE_SHADER_WRITE) u |= MTLTextureUsageShaderWrite;
        if (usage & MT8_NATIVE_USAGE_RENDER_TARGET) u |= MTLTextureUsageRenderTarget;
        descriptor.usage = u;
        id<MTLTexture> mtl = [heap.heap newTextureWithDescriptor:descriptor];
        if (!mtl) { nm_set_error_c(err, err_cap, "heap Metal texture allocation failed"); return -3; }
        if (label && *label) mtl.label = @(label);
        MT8NMTexture *t = [MT8NMTexture new];
        t.mtl = mtl; t.gpu = gpu; t.width = width; t.height = height; t.mipmaps = mipmaps ? mipmaps : 1; t.format = format;
        t.label = label ? [NSString stringWithUTF8String:label] : @"";
        t.resident = YES; t.residencyAllocation = mtl;
        nm_register_allocation(gpu, mtl);
        uint64_t estimate = (uint64_t)width * (uint64_t)height * 4ull * (uint64_t)(mipmaps ? mipmaps : 1);
        nm_register_object(gpu, t, MT8_NATIVE_RK_TEXTURE, estimate, t.label);
        if (!nm_attach_heap_child(heap, t)) { nm_destroy_resource(t); nm_set_error_c(err, err_cap, "heap unavailable"); return -4; }
        *out = (__bridge_retained void *)t;
        return 0;
    }
}

int mt8_native_texture_view_create(MT8NativeTexture texture_handle, MT8NativePixelFormat format,
                                   uint32_t first_mip, uint32_t mip_count,
                                   uint32_t first_slice, uint32_t slice_count,
                                   const char *label, MT8NativeTextureView *out,
                                   char *err, size_t err_cap) {
    if (!texture_handle || !out || !mip_count || !slice_count) { nm_set_error_c(err, err_cap, "invalid texture view arguments"); return -1; }
    *out = NULL;
    MT8NMTexture *texture = (__bridge MT8NMTexture *)texture_handle;
    if (!nm_validate_resource(texture, MT8_NATIVE_RK_TEXTURE, texture.gpu)) { nm_set_error_c(err, err_cap, "invalid/destroyed parent texture"); return -2; }
    MTLPixelFormat pixel_format = nm_pixel_format(format);
    if (pixel_format == MTLPixelFormatInvalid) { nm_set_error_c(err, err_cap, "unsupported view pixel format"); return -3; }
    if (first_mip + mip_count > (texture.mipmaps ? texture.mipmaps : 1u)) { nm_set_error_c(err, err_cap, "view mip range out of bounds"); return -4; }
    MT8NMGPU *gpu = texture.gpu;
    @autoreleasepool {
        id<MTLTexture> view = [texture.mtl newTextureViewWithPixelFormat:pixel_format
                                                             textureType:MTLTextureType2D
                                                                  levels:NSMakeRange(first_mip, mip_count)
                                                                  slices:NSMakeRange(first_slice, slice_count)];
        if (!view) { nm_set_error_c(err, err_cap, "Metal texture view creation failed"); return -5; }
        if (label && *label) view.label = @(label);
        MT8NMTextureView *v = [MT8NMTextureView new];
        v.mtl = view; v.gpu = gpu; v.width = texture.width; v.height = texture.height; v.format = format;
        nm_register_object(gpu, v, MT8_NATIVE_RK_TEXTURE_VIEW, 0, label ? @(label) : @"texture-view");
        @synchronized (gpu) {
            if (texture.destroyed || texture.generation == 0) {
                gpu.rejectedInvalidHandles++;
                nm_destroy_resource(v);
                nm_set_error_c(err, err_cap, "parent texture was destroyed");
                return -6;
            }
            texture.childRefs++;
            v.parentResource = texture;
        }
        *out = (__bridge_retained void *)v;
        return 0;
    }
}
void mt8_native_texture_view_destroy(MT8NativeTextureView handle) {
    if (!handle) return;
    @autoreleasepool { MT8NMTextureView *v = (__bridge_transfer MT8NMTextureView *)handle; nm_destroy_resource(v); }
}
uint32_t mt8_native_texture_view_width(MT8NativeTextureView handle) { return handle ? ((__bridge MT8NMTextureView *)handle).width : 0; }
uint32_t mt8_native_texture_view_height(MT8NativeTextureView handle) { return handle ? ((__bridge MT8NMTextureView *)handle).height : 0; }

static MTLSamplerMinMagFilter nm_minmag_filter(uint32_t f) { return f == MT8_NATIVE_FILTER_LINEAR ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest; }
static MTLSamplerMipFilter nm_mip_filter(uint32_t f) {
    if (f == MT8_NATIVE_FILTER_LINEAR) return MTLSamplerMipFilterLinear;
    if (f == MT8_NATIVE_FILTER_NEAREST) return MTLSamplerMipFilterNearest;
    return MTLSamplerMipFilterNotMipmapped;
}
static MTLSamplerAddressMode nm_address_mode(uint32_t m) {
    switch (m) {
        case MT8_NATIVE_ADDRESS_MIRRORED_REPEAT: return MTLSamplerAddressModeMirrorRepeat;
        case MT8_NATIVE_ADDRESS_CLAMP_TO_EDGE: return MTLSamplerAddressModeClampToEdge;
        case MT8_NATIVE_ADDRESS_CLAMP_TO_ZERO: return MTLSamplerAddressModeClampToZero;
        case MT8_NATIVE_ADDRESS_REPEAT: default: return MTLSamplerAddressModeRepeat;
    }
}
int mt8_native_sampler_create(MT8NativeGPU gpu_handle, const MT8NativeSamplerDesc *desc,
                              const char *label, MT8NativeSampler *out, char *err, size_t err_cap) {
    if (!gpu_handle || !desc || !out) { nm_set_error_c(err, err_cap, "invalid sampler arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = nm_minmag_filter(desc->min_filter);
        d.magFilter = nm_minmag_filter(desc->mag_filter);
        d.mipFilter = nm_mip_filter(desc->mip_filter);
        d.sAddressMode = nm_address_mode(desc->address_u);
        d.tAddressMode = nm_address_mode(desc->address_v);
        d.rAddressMode = nm_address_mode(desc->address_w);
        uint32_t aniso = desc->max_anisotropy ? desc->max_anisotropy : 1u;
        if (aniso > 16u) aniso = 16u;
        d.maxAnisotropy = (NSUInteger)aniso;
        d.lodMinClamp = desc->min_lod;
        d.lodMaxClamp = desc->max_lod > desc->min_lod ? desc->max_lod : desc->min_lod;
        d.lodBias = desc->lod_bias;
        if (desc->compare_enable) {
            d.compareFunction = (MTLCompareFunction)desc->compare_func;
            d.supportArgumentBuffers = YES;
        }
        id<MTLSamplerState> state = [gpu.device newSamplerStateWithDescriptor:d];
        if (!state) { nm_set_error_c(err, err_cap, "Metal sampler creation failed"); return -2; }
        MT8NMSampler *s = [MT8NMSampler new];
        s.state = state; s.gpu = gpu;
        nm_register_object(gpu, s, MT8_NATIVE_RK_SAMPLER, 0, label ? @(label) : @"sampler");
        *out = (__bridge_retained void *)s;
        return 0;
    }
}
void mt8_native_sampler_destroy(MT8NativeSampler handle) {
    if (!handle) return;
    @autoreleasepool { MT8NMSampler *s = (__bridge_transfer MT8NMSampler *)handle; nm_destroy_resource(s); }
}
int mt8_native_argtable_set_texture_view(MT8NativeArgumentTable table_handle, uint32_t index,
                                         MT8NativeTextureView view_handle) {
    if (!table_handle || !view_handle) return -1;
    MT8NMArgTable *table = (__bridge MT8NMArgTable *)table_handle;
    MT8NMTextureView *view = (__bridge MT8NMTextureView *)view_handle;
    if (!nm_validate_resource(table, MT8_NATIVE_RK_ARGUMENT_TABLE, table.gpu)) return -3;
    if (!nm_validate_resource(view, MT8_NATIVE_RK_TEXTURE_VIEW, table.gpu)) return -4;
    if (index >= table.maxTextures) return -2;
    nm_table_add_resource(table, view);
    table.gpu.bindUpdates++;
    [table.table setTexture:view.mtl.gpuResourceID atIndex:index];
    return 0;
}
int mt8_native_argtable_set_sampler(MT8NativeArgumentTable table_handle, uint32_t index,
                                    MT8NativeSampler sampler_handle) {
    if (!table_handle || !sampler_handle) return -1;
    MT8NMArgTable *table = (__bridge MT8NMArgTable *)table_handle;
    MT8NMSampler *sampler = (__bridge MT8NMSampler *)sampler_handle;
    if (!nm_validate_resource(table, MT8_NATIVE_RK_ARGUMENT_TABLE, table.gpu)) return -3;
    if (!nm_validate_resource(sampler, MT8_NATIVE_RK_SAMPLER, table.gpu)) return -4;
    if (index >= table.maxSamplers) return -2;
    nm_table_add_resource(table, sampler);
    table.gpu.bindUpdates++;
    [table.table setSamplerState:sampler.state.gpuResourceID atIndex:index];
    return 0;
}

int mt8_native_registry_stats(MT8NativeGPU gpu_handle, MT8NativeRegistryStats *out) {
    if (!gpu_handle || !out) return -1;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @synchronized (gpu) {
        memset(out, 0, sizeof(*out));
        out->live_total = gpu.liveTotal;
        out->live_buffers = gpu.liveBuffers;
        out->live_textures = gpu.liveTextures;
        out->live_texture_views = gpu.liveTextureViews;
        out->live_samplers = gpu.liveSamplers;
        out->live_heaps = gpu.liveHeaps;
        out->live_shader_libraries = gpu.liveShaderLibraries;
        out->live_compute_pipelines = gpu.liveComputePipelines;
        out->live_render_pipelines = gpu.liveRenderPipelines;
        out->live_argument_tables = gpu.liveArgumentTables;
        out->live_timestamp_pools = gpu.liveTimestampPools;
        out->live_fences = gpu.liveFences;
        out->live_commands = gpu.liveCommands;
        out->destroy_pending = gpu.destroyPending;
        out->retired_total = gpu.retiredTotal;
        out->rejected_invalid_handles = gpu.rejectedInvalidHandles;
        out->bind_updates = gpu.bindUpdates;
        out->committed_commands = gpu.committedCommands;
        out->buffer_bytes_live = gpu.bufferBytesLive;
        out->texture_bytes_live = gpu.textureBytesLive;
        out->heap_bytes_live = gpu.heapBytesLive;
        out->next_generation = gpu.nextGeneration;
    }
    return 0;
}
uint64_t mt8_native_resource_generation(void *handle) {
    if (!handle) return 0;
    MT8NMResourceBase *r = (__bridge MT8NMResourceBase *)handle;
    return r.generation;
}
uint32_t mt8_native_resource_kind(void *handle) {
    if (!handle) return 0;
    MT8NMResourceBase *r = (__bridge MT8NMResourceBase *)handle;
    return r.resourceKind;
}

int mt8_native_render_draw_indexed(MT8NativeRenderEncoder handle, MT8NativeBuffer index_buffer_handle,
                                   uint64_t index_offset, uint32_t index_count,
                                   uint32_t instance_count) {
    if (!handle || !index_buffer_handle || !index_count || !instance_count || (index_offset & 3ull)) return -1;
    MT8NMRenderEncoder *r = (__bridge MT8NMRenderEncoder *)handle;
    if (r.ended) return -2;
    MT8NMBuffer *index_buffer = (__bridge MT8NMBuffer *)index_buffer_handle;
    if (!nm_validate_resource(index_buffer, MT8_NATIVE_RK_BUFFER, r.command.gpu)) return -3;
    if (index_offset > index_buffer.length || (uint64_t)index_count * 4ull > index_buffer.length - index_offset) return -4;
    [r.command trackResource:index_buffer];
    [r.encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                           indexCount:index_count
                            indexType:MTLIndexTypeUInt32
                          indexBuffer:index_buffer.mtl.gpuAddress + index_offset
                    indexBufferLength:(NSUInteger)(index_buffer.length - index_offset)
                        instanceCount:instance_count];
    return 0;
}
int mt8_native_render_draw_indexed_indirect(MT8NativeRenderEncoder handle,
                                            MT8NativeBuffer index_buffer_handle, uint64_t index_offset,
                                            MT8NativeBuffer indirect_handle, uint64_t indirect_offset) {
    if (!handle || !index_buffer_handle || !indirect_handle || (index_offset & 3ull) || (indirect_offset & 3ull)) return -1;
    MT8NMRenderEncoder *r = (__bridge MT8NMRenderEncoder *)handle;
    if (r.ended) return -2;
    MT8NMBuffer *index_buffer = (__bridge MT8NMBuffer *)index_buffer_handle;
    MT8NMBuffer *indirect = (__bridge MT8NMBuffer *)indirect_handle;
    if (!nm_validate_resource(index_buffer, MT8_NATIVE_RK_BUFFER, r.command.gpu)) return -3;
    if (!nm_validate_resource(indirect, MT8_NATIVE_RK_BUFFER, r.command.gpu)) return -4;
    if (index_offset > index_buffer.length || indirect_offset + 20ull > indirect.length) return -5;
    [r.command trackResource:index_buffer];
    [r.command trackResource:indirect];
    [r.encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexType:MTLIndexTypeUInt32
                          indexBuffer:index_buffer.mtl.gpuAddress + index_offset
                    indexBufferLength:(NSUInteger)(index_buffer.length - index_offset)
                       indirectBuffer:indirect.mtl.gpuAddress + indirect_offset];
    return 0;
}

/* ---- genuine Metal 4 GPU execution timestamps (MTL4CounterHeap) ---- */
int mt8_native_timestamp_pool_create(MT8NativeGPU gpu_handle, uint32_t count, const char *label,
                                     MT8NativeTimestampPool *out, char *err, size_t err_cap) {
    if (!gpu_handle || !out || count == 0 || count > 65536) { nm_set_error_c(err, err_cap, "invalid timestamp pool arguments"); return -1; }
    *out = NULL;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    @autoreleasepool {
        MTL4CounterHeapDescriptor *descriptor = [MTL4CounterHeapDescriptor new];
        descriptor.type = MTL4CounterHeapTypeTimestamp;
        descriptor.count = count;
        NSError *e = nil;
        id<MTL4CounterHeap> heap = [gpu.device newCounterHeapWithDescriptor:descriptor error:&e];
        if (!heap) { nm_set_error(err, err_cap, "Metal 4 timestamp counter heap unavailable: %s", e.localizedDescription.UTF8String ?: "error"); return -2; }
        if (label && *label) heap.label = @(label);
        MT8NMTimestampPool *pool = [MT8NMTimestampPool new];
        pool.heap = heap;
        pool.gpu = gpu;
        pool.count = count;
        NSUInteger bytes = (count + 7u) / 8u;
        pool.written = [NSMutableData dataWithLength:bytes];
        pool.available = [NSMutableData dataWithLength:bytes];
        nm_register_object(gpu, pool, MT8_NATIVE_RK_TIMESTAMP_POOL, (uint64_t)count * 8ull, label ? @(label) : @"timestamp-pool");
        *out = (__bridge_retained void *)pool;
        return 0;
    }
}
void mt8_native_timestamp_pool_destroy(MT8NativeTimestampPool handle) {
    if (!handle) return;
    @autoreleasepool { MT8NMTimestampPool *p = (__bridge_transfer MT8NMTimestampPool *)handle; nm_destroy_resource(p); }
}
uint32_t mt8_native_timestamp_pool_count(MT8NativeTimestampPool handle) { return handle ? ((__bridge MT8NMTimestampPool *)handle).count : 0; }
int mt8_native_timestamp_pool_reset(MT8NativeTimestampPool handle, uint32_t first, uint32_t count) {
    if (!handle) return -1;
    MT8NMTimestampPool *p = (__bridge MT8NMTimestampPool *)handle;
    if (!nm_validate_resource(p, MT8_NATIVE_RK_TIMESTAMP_POOL, p.gpu)) return -2;
    if (first >= p.count || count == 0) return 0;
    uint64_t end = (uint64_t)first + count;
    if (end > p.count) end = p.count;
    @synchronized (p.gpu) {
        uint8_t *w = (uint8_t *)p.written.mutableBytes;
        uint8_t *a = (uint8_t *)p.available.mutableBytes;
        for (uint32_t i = first; i < (uint32_t)end; i++) {
            w[i >> 3] &= (uint8_t)~(1u << (i & 7));
            a[i >> 3] &= (uint8_t)~(1u << (i & 7));
        }
    }
    return 0;
}
static int nm_ts_note_write(MT8NMCommand *cmd, MT8NMResourceBase *pool_base, uint32_t index, MT8NMTimestampPool **out_pool) {
    if (!cmd || !pool_base) return -1;
    if (!nm_validate_resource(pool_base, MT8_NATIVE_RK_TIMESTAMP_POOL, cmd.gpu)) return -3;
    MT8NMTimestampPool *p = (MT8NMTimestampPool *)pool_base;
    if (index >= p.count) return -4;
    @synchronized (cmd.gpu) {
        uint8_t *w = (uint8_t *)p.written.mutableBytes;
        uint8_t *a = (uint8_t *)p.available.mutableBytes;
        w[index >> 3] |= (uint8_t)(1u << (index & 7));
        a[index >> 3] &= (uint8_t)~(1u << (index & 7));
    }
    [cmd keep:p];
    [cmd trackResource:p];
    @synchronized (cmd) {
        if ([cmd.timestampPools indexOfObjectIdenticalTo:p] == NSNotFound) [cmd.timestampPools addObject:p];
    }
    if (out_pool) *out_pool = p;
    return 0;
}
int mt8_native_cmd_write_timestamp(MT8NativeCommand cmd_handle, MT8NativeTimestampPool pool_handle, uint32_t index) {
    if (!cmd_handle || !pool_handle) return -1;
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)cmd_handle;
    if (!cmd.begun || cmd.committed) return -2;
    MT8NMTimestampPool *pool = nil;
    int rc = nm_ts_note_write(cmd, (__bridge MT8NMResourceBase *)pool_handle, index, &pool);
    if (rc) return rc;
    [cmd.buffer writeTimestampIntoHeap:pool.heap atIndex:index];
    return 0;
}
int mt8_native_compute_write_timestamp(MT8NativeComputeEncoder handle, MT8NativeTimestampPool pool_handle,
                                       uint32_t index, uint32_t precise) {
    if (!handle || !pool_handle) return -1;
    MT8NMComputeEncoder *w = (__bridge MT8NMComputeEncoder *)handle;
    if (w.ended) return -2;
    MT8NMTimestampPool *pool = nil;
    int rc = nm_ts_note_write(w.command, (__bridge MT8NMResourceBase *)pool_handle, index, &pool);
    if (rc) return rc;
    [w.encoder writeTimestampWithGranularity:(precise ? MTL4TimestampGranularityPrecise : MTL4TimestampGranularityRelaxed)
                                     intoHeap:pool.heap atIndex:index];
    return 0;
}
int mt8_native_render_write_timestamp(MT8NativeRenderEncoder handle, MT8NativeTimestampPool pool_handle,
                                      uint32_t index, uint32_t stage_mask, uint32_t precise) {
    if (!handle || !pool_handle || !stage_mask) return -1;
    MT8NMRenderEncoder *w = (__bridge MT8NMRenderEncoder *)handle;
    if (w.ended) return -2;
    MT8NMTimestampPool *pool = nil;
    int rc = nm_ts_note_write(w.command, (__bridge MT8NMResourceBase *)pool_handle, index, &pool);
    if (rc) return rc;
    MTLRenderStages stages = 0;
    if (stage_mask & MT8_NATIVE_RENDER_STAGE_VERTEX) stages |= MTLRenderStageVertex;
    if (stage_mask & MT8_NATIVE_RENDER_STAGE_FRAGMENT) stages |= MTLRenderStageFragment;
    if (!stages) stages = MTLRenderStageFragment;
    [w.encoder writeTimestampWithGranularity:(precise ? MTL4TimestampGranularityPrecise : MTL4TimestampGranularityRelaxed)
                                  afterStage:stages intoHeap:pool.heap atIndex:index];
    return 0;
}
static inline BOOL nm_ts_bit(NSMutableData *d, uint32_t idx) {
    uint8_t *b = (uint8_t *)d.mutableBytes;
    return (b[idx >> 3] >> (idx & 7)) & 1u;
}
static inline void nm_ts_set(NSMutableData *d, uint32_t idx, BOOL v) {
    uint8_t *b = (uint8_t *)d.mutableBytes;
    if (v) b[idx >> 3] |= (uint8_t)(1u << (idx & 7));
    else b[idx >> 3] &= (uint8_t)~(1u << (idx & 7));
}
int mt8_native_timestamp_pool_get_results(MT8NativeTimestampPool handle, uint32_t first, uint32_t count,
                                          size_t data_size, void *data, uint64_t stride,
                                          uint32_t flags, uint32_t *out_vk_result) {
    if (!out_vk_result) return -1;
    *out_vk_result = 0;
    if (!handle) return -2;
    MT8NMTimestampPool *p = (__bridge MT8NMTimestampPool *)handle;
    if (!nm_validate_resource(p, MT8_NATIVE_RK_TIMESTAMP_POOL, p.gpu)) { *out_vk_result = 2; return -3; }
    if ((uint64_t)first + count > p.count) { *out_vk_result = 2; return -4; }
    const BOOL is64 = (flags & MT8_NATIVE_TIMESTAMP_64BIT) != 0;
    const BOOL wait = (flags & MT8_NATIVE_TIMESTAMP_WAIT) != 0;
    const BOOL withAvail = (flags & MT8_NATIVE_TIMESTAMP_WITH_AVAILABILITY) != 0;
    const BOOL partial = (flags & MT8_NATIVE_TIMESTAMP_PARTIAL) != 0;
    const size_t valueBytes = is64 ? 8u : 4u;
    const size_t elemBytes = valueBytes + (withAvail ? 4u : 0u);
    if (!stride) stride = elemBytes;
    size_t needed = count ? (size_t)(count - 1) * (size_t)stride + elemBytes : 0;
    if (data && data_size < needed) { *out_vk_result = 2; return 0; }
    if (count == 0) { *out_vk_result = 0; return 0; }

    BOOL signaled = NO;
    @synchronized (p.gpu) {
        if (p.hasFence && p.lastFence) signaled = (p.lastFence.event.signaledValue >= p.lastFenceValue);
        else signaled = YES; /* no fence association: caller-ordered CPU resolve */
    }
    if (!signaled && wait) {
        MT8NMFence *f = p.lastFence;
        BOOL ok = f ? [f.event waitUntilSignaledValue:p.lastFenceValue timeoutMS:5000] : NO;
        signaled = ok;
    }
    BOOL anyReady = NO, allReady = YES;
    @synchronized (p.gpu) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t qi = first + i;
            BOOL w = nm_ts_bit(p.written, qi);
            BOOL a = nm_ts_bit(p.available, qi);
            BOOL ready = w && (a || signaled);
            if (ready) anyReady = YES;
            else allReady = NO;
        }
    }
    if (!allReady && !(partial && anyReady)) {
        *out_vk_result = 1; /* VK_NOT_READY */
        return 0;
    }
    NSData *resolved = nil;
    if (anyReady) {
        resolved = [p.heap resolveCounterRange:NSMakeRange(first, count)];
        if (!resolved || resolved.length < (NSUInteger)count * sizeof(MTL4TimestampHeapEntry)) {
            *out_vk_result = 2; return 0;
        }
    }
    const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)resolved.bytes;
    BOOL sawAvailable = NO;
    @synchronized (p.gpu) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t qi = first + i;
            BOOL w = nm_ts_bit(p.written, qi);
            BOOL a = nm_ts_bit(p.available, qi);
            BOOL avail = w && (a || signaled);
            if (avail && !a && entries) {
                nm_ts_set(p.available, qi, YES);
                a = YES;
            }
            uint64_t ts = 0;
            if (avail && entries) ts = entries[i].timestamp;
            if (avail) sawAvailable = YES;
            if (data) {
                uint8_t *dst = (uint8_t *)data + (size_t)i * (size_t)stride;
                if (is64) memcpy(dst, &ts, 8);
                else { uint32_t lo = (uint32_t)ts; memcpy(dst, &lo, 4); }
                if (withAvail) { uint32_t av = avail ? 1u : 0u; memcpy(dst + valueBytes, &av, 4); }
            }
        }
    }
    if (!allReady && !sawAvailable) { *out_vk_result = 1; return 0; }
    *out_vk_result = 0;
    return 0;
}
int mt8_native_gpu_timestamp_frequency(MT8NativeGPU gpu_handle, uint64_t *out_hz) {
    if (!gpu_handle || !out_hz) return -1;
    MT8NMGPU *gpu = (__bridge MT8NMGPU *)gpu_handle;
    uint64_t hz = 0;
    if ([gpu.device respondsToSelector:@selector(queryTimestampFrequency)]) hz = [gpu.device queryTimestampFrequency];
    *out_hz = hz;
    return hz ? 0 : -2;
}
double mt8_native_gpu_timestamp_period_ns(MT8NativeGPU gpu_handle) {
    uint64_t hz = 0;
    if (mt8_native_gpu_timestamp_frequency(gpu_handle, &hz) || !hz) return 0.0;
    return 1000000000.0 / (double)hz;
}
int mt8_native_cmd_gpu_times(MT8NativeCommand cmd_handle, double *out_start_s, double *out_end_s) {
    if (!cmd_handle) return -1;
    MT8NMCommand *cmd = (__bridge MT8NMCommand *)cmd_handle;
    BOOL done = NO; double s = 0, e = 0;
    @synchronized (cmd.condition) { done = cmd.feedbackDone; s = cmd.gpuStart; e = cmd.gpuEnd; }
    if (!done) return -2;
    if (out_start_s) *out_start_s = s;
    if (out_end_s) *out_end_s = e;
    return 0;
}

/* ---------------- focused GPU regression / retail startup self-test ---------------- */

static const char *const nm_selftest_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void mt8_selftest_buffer(device uint *in [[buffer(0)]], device uint *out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
    "    out[gid] = in[gid] * 3u + 7u;\n"
    "}\n"
    "kernel void mt8_selftest_texture(texture2d<float, access::write> out [[texture(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x < out.get_width() && gid.y < out.get_height())\n"
    "        out.write(float4(float(gid.x * 16u) / 255.0f, float(gid.y * 16u) / 255.0f, 42.0f / 255.0f, 1.0f), gid);\n"
    "}\n"
    "kernel void mt8_selftest_sample(texture2d<float, access::sample> tex [[texture(0)]], sampler samp [[sampler(0)]], device float4 *out [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x == 0 && gid.y == 0) out[0] = tex.sample(samp, float2(4.5 / 8.0, 4.5 / 8.0));\n"
    "}\n"
    "struct MTSelfVOut { float4 pos [[position]]; float4 col; };\n"
    "vertex MTSelfVOut mt8_selftest_vs(uint vid [[vertex_id]]) {\n"
    "    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
    "    MTSelfVOut o; o.pos = float4(p[vid], 0.0, 1.0); o.col = float4(0.25, 0.5, 0.75, 1.0); return o;\n"
    "}\n"
    "fragment float4 mt8_selftest_fs(MTSelfVOut in [[stage_in]]) { return in.col; }\n";

static void nm_report(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[MT8-NATIVE] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    fflush(stderr);
    va_end(ap);
}

static int nm_cmd_commit_wait(MT8NativeCommand cmd, MT8NativeFence fence,
                              const char *what) {
    char err[512] = {0};
    uint64_t value = 0;
    if (mt8_native_cmd_commit(cmd, fence, &value, err, sizeof err)) {
        nm_report("FAIL %s commit: %s", what, err); return -1;
    }
    if (mt8_native_fence_wait(fence, value, 5000)) {
        nm_report("FAIL %s fence wait timeout value=%llu", what, (unsigned long long)value); return -2;
    }
    if (mt8_native_cmd_wait_feedback(cmd, 5000)) {
        MT8NMCommand *c = (__bridge MT8NMCommand *)cmd;
        nm_report("FAIL %s feedback wait failed error=%s done=%d", what,
                  c.feedbackError.localizedDescription.UTF8String ?: "none", (int)c.feedbackDone);
        return -3;
    }
    return 0;
}

int mt8_native_selftest_run(void) {
    @autoreleasepool {
        char err[512] = {0};
        char name[256] = {0};
        uint64_t working_set = 0;
        uint32_t metal4 = 0;
        MT8NativeGPU gpu = NULL;
        int rc = mt8_native_gpu_create(&gpu, name, sizeof name, &working_set, &metal4, err, sizeof err);
        if (rc) { nm_report("FAIL device create rc=%d: %s", rc, err); return 1; }
        nm_report("device name=%s metal4=%u working_set=%llu MiB", name, metal4,
                  (unsigned long long)(working_set >> 20));
        nm_report("PASS device-queue metal4=%u", metal4);
        int checks = 1;

        MT8NativeFence fence = NULL;
        MT8NativeShaderLibrary source_lib = NULL;
        MT8NativeShaderLibrary aot_lib = NULL;
        MT8NativeComputePipeline buffer_pipe = NULL, texture_pipe = NULL;
        MT8NativeRenderPipeline render_pipe = NULL;
        MT8NativeBuffer in_buf = NULL, out_buf = NULL, readback = NULL;
        MT8NativeTexture texture = NULL, render_target = NULL;
        MT8NativeArgumentTable table = NULL;
        MT8NativeCommand cmd = NULL;
        MT8NativeComputePipeline sample_pipe = NULL, aot_pipe = NULL;
        MT8NativeTimestampPool ts_pool = NULL;
        MT8NativeHeap heap = NULL, pheap = NULL;
        MT8NativeBuffer heap_buf = NULL, heap_out = NULL, sample_out = NULL;
        MT8NativeTexture heap_tex = NULL;
        MT8NativeTextureView view = NULL;
        MT8NativeSampler sampler = NULL;
        MT8NativeArgumentTable sample_tbl = NULL;
        MT8NativeRegistryStats stats0;
        double gpu_start_s = 0.0, gpu_end_s = 0.0;
        memset(&stats0, 0, sizeof stats0);
        mt8_native_registry_stats(gpu, &stats0);
        if (mt8_native_fence_create(gpu, &fence, err, sizeof err)) {
            nm_report("FAIL fence create: %s", err); goto cleanup;
        }
        if (mt8_native_timestamp_pool_create(gpu, 8, "selftest-gpu-timestamps", &ts_pool, err, sizeof err)) {
            nm_report("FAIL timestamp pool create: %s", err); goto cleanup;
        }
        if (mt8_native_shader_library_from_source(gpu, nm_selftest_msl, &source_lib, err, sizeof err)) {
            nm_report("FAIL shader source: %s", err); goto cleanup;
        }
        const char *aot_path = getenv("MT8_NATIVE_METAL4_TEST_METALLIB");
        if (aot_path && *aot_path) {
            if (mt8_native_shader_library_from_file(gpu, aot_path, &aot_lib, err, sizeof err)) {
                nm_report("FAIL AOT metallib %s: %s", aot_path, err); goto cleanup;
            }
            nm_report("PASS aot-library-load path=%s", aot_path);
            checks++;
            if (mt8_native_compute_pipeline_create(aot_lib, "mt8_selftest_buffer", "selftest-aot-buffer", &aot_pipe, err, sizeof err)) {
                nm_report("FAIL AOT compute pipeline: %s", err); goto cleanup;
            }
        }
        if (mt8_native_compute_pipeline_create(source_lib, "mt8_selftest_buffer", "selftest-buffer", &buffer_pipe, err, sizeof err)) {
            nm_report("FAIL compute buffer pipeline: %s", err); goto cleanup;
        }
        if (mt8_native_compute_pipeline_create(source_lib, "mt8_selftest_texture", "selftest-texture", &texture_pipe, err, sizeof err)) {
            nm_report("FAIL compute texture pipeline: %s", err); goto cleanup;
        }
        if (mt8_native_compute_pipeline_create(source_lib, "mt8_selftest_sample", "selftest-sample", &sample_pipe, err, sizeof err)) {
            nm_report("FAIL compute sample pipeline: %s", err); goto cleanup;
        }
        if (mt8_native_render_pipeline_create(source_lib, "mt8_selftest_vs", "mt8_selftest_fs",
                                              MT8_NATIVE_PF_RGBA8_UNORM, "selftest-render",
                                              &render_pipe, err, sizeof err)) {
            nm_report("FAIL render pipeline: %s", err); goto cleanup;
        }
        nm_report("PASS pipelines compute=3 render=1");

        /* 1. Argument-table buffer binding, compute dispatch, fence and deferred resource retirement. */
        uint32_t input[64], output[64];
        for (uint32_t i = 0; i < 64; i++) { input[i] = i * 5u + 1u; output[i] = 0; }
        if (mt8_native_buffer_create(gpu, sizeof input, MT8_NATIVE_STORAGE_SHARED, input, "selftest-in", &in_buf, err, sizeof err) ||
            mt8_native_buffer_create(gpu, sizeof output, MT8_NATIVE_STORAGE_SHARED, output, "selftest-out", &out_buf, err, sizeof err)) {
            nm_report("FAIL buffer create: %s", err); goto cleanup;
        }
        if (mt8_native_argtable_create(gpu, 2, 0, 0, &table, err, sizeof err) ||
            mt8_native_argtable_set_buffer(table, 0, in_buf, 0) ||
            mt8_native_argtable_set_buffer(table, 1, out_buf, 0)) {
            nm_report("FAIL buffer argtable: %s", err); goto cleanup;
        }
        if (mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err)) {
            nm_report("FAIL cmd begin: %s", err); goto cleanup;
        }
        uint64_t t0 = nm_now_ns();
        MT8NativeComputeEncoder cenc = NULL;
        if (mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
            mt8_native_compute_set_pipeline(cenc, buffer_pipe) ||
            mt8_native_compute_set_args(cenc, table) ||
            mt8_native_compute_write_timestamp(cenc, ts_pool, 0, 1) ||
            mt8_native_compute_dispatch(cenc, 64, 1, 1, 32, 1, 1) ||
            mt8_native_compute_write_timestamp(cenc, ts_pool, 1, 1)) {
            nm_report("FAIL buffer encode: %s", err); goto cleanup;
        }
        /* The input handle is destroyed while the command is encoded/in flight: the command must
         * keep the wrapper alive and retire residency only when its feedback arrives. */
        mt8_native_buffer_destroy(in_buf); in_buf = NULL;
        mt8_native_compute_end(cenc);
        if (nm_cmd_commit_wait(cmd, fence, "buffer-dispatch")) goto cleanup;
        uint32_t *got = mt8_native_buffer_contents(out_buf);
        int bad = 0;
        for (uint32_t i = 0; i < 64; i++) if (got[i] != input[i] * 3u + 7u) bad++;
        if (bad) { nm_report("FAIL buffer-dispatch mismatches=%d", bad); goto cleanup; }
        nm_report("PASS compute-buffer-binding checks=64 threads=64 deferred-retire=1 elapsed_us=%.1f",
                  (nm_now_ns() - t0) / 1000.0);
        checks++;
        mt8_native_cmd_destroy(cmd); cmd = NULL;
        mt8_native_argtable_destroy(table); table = NULL;
        mt8_native_buffer_destroy(out_buf); out_buf = NULL;

        if (aot_pipe) {
            uint32_t aot_in[64], aot_out[64];
            for (uint32_t i = 0; i < 64; i++) { aot_in[i] = i * 11u + 3u; aot_out[i] = 0; }
            if (mt8_native_buffer_create(gpu, sizeof aot_in, MT8_NATIVE_STORAGE_SHARED, aot_in, "selftest-aot-in", &in_buf, err, sizeof err) ||
                mt8_native_buffer_create(gpu, sizeof aot_out, MT8_NATIVE_STORAGE_SHARED, aot_out, "selftest-aot-out", &out_buf, err, sizeof err) ||
                mt8_native_argtable_create(gpu, 2, 0, 0, &table, err, sizeof err) ||
                mt8_native_argtable_set_buffer(table, 0, in_buf, 0) ||
                mt8_native_argtable_set_buffer(table, 1, out_buf, 0) ||
                mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err)) {
                nm_report("FAIL AOT execution setup: %s", err); goto cleanup;
            }
            if (mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
                mt8_native_compute_set_pipeline(cenc, aot_pipe) ||
                mt8_native_compute_set_args(cenc, table) ||
                mt8_native_compute_dispatch(cenc, 64, 1, 1, 32, 1, 1)) {
                nm_report("FAIL AOT execution encode: %s", err); goto cleanup;
            }
            mt8_native_compute_end(cenc); cenc = NULL;
            t0 = nm_now_ns();
            if (nm_cmd_commit_wait(cmd, fence, "aot-buffer-dispatch")) goto cleanup;
            uint32_t *agot = mt8_native_buffer_contents(out_buf);
            int abad = 0;
            for (uint32_t i = 0; i < 64; i++) if (agot[i] != aot_in[i] * 3u + 7u) abad++;
            if (abad) { nm_report("FAIL AOT dispatch mismatches=%d", abad); goto cleanup; }
            nm_report("PASS aot-metallib-compute-execution function=mt8_selftest_buffer checks=64 elapsed_us=%.1f", (nm_now_ns() - t0) / 1000.0);
            checks++;
            mt8_native_cmd_destroy(cmd); cmd = NULL;
            mt8_native_argtable_destroy(table); table = NULL;
            mt8_native_buffer_destroy(in_buf); in_buf = NULL;
            mt8_native_buffer_destroy(out_buf); out_buf = NULL;
        }

        /* 2. Texture resource-ID binding in an argument table, compute write, barrier and copy to shared buffer. */
        if (mt8_native_texture_create_2d(gpu, 16, 16, 1, MT8_NATIVE_PF_RGBA8_UNORM,
                                         MT8_NATIVE_USAGE_SHADER_READ | MT8_NATIVE_USAGE_SHADER_WRITE,
                                         MT8_NATIVE_STORAGE_PRIVATE, "selftest-tex", &texture, err, sizeof err)) {
            nm_report("FAIL texture create: %s", err); goto cleanup;
        }
        if (mt8_native_buffer_create(gpu, 16 * 16 * 4, MT8_NATIVE_STORAGE_SHARED, NULL, "selftest-readback", &readback, err, sizeof err)) {
            nm_report("FAIL readback create: %s", err); goto cleanup;
        }
        if (mt8_native_argtable_create(gpu, 0, 1, 0, &table, err, sizeof err) ||
            mt8_native_argtable_set_texture(table, 0, texture)) {
            nm_report("FAIL texture argtable: %s", err); goto cleanup;
        }
        if (mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err) ||
            mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
            mt8_native_compute_set_pipeline(cenc, texture_pipe) ||
            mt8_native_compute_set_args(cenc, table) ||
            mt8_native_compute_dispatch(cenc, 16, 16, 1, 8, 8, 1) ||
            mt8_native_compute_copy_texture_to_buffer(cenc, texture, readback, 0, 16 * 4)) {
            nm_report("FAIL texture encode: %s", err); goto cleanup;
        }
        mt8_native_compute_end(cenc);
        t0 = nm_now_ns();
        if (nm_cmd_commit_wait(cmd, fence, "texture-dispatch")) goto cleanup;
        uint8_t *pixels = mt8_native_buffer_contents(readback);
        bad = 0;
        for (uint32_t y = 0; y < 16; y++) for (uint32_t x = 0; x < 16; x++) {
            uint8_t *p = pixels + (y * 16 + x) * 4;
            if (abs((int)p[0] - (int)(x * 16)) > 1 || abs((int)p[1] - (int)(y * 16)) > 1 || abs((int)p[2] - 42) > 1 || p[3] != 255) bad++;
        }
        if (bad) { nm_report("FAIL texture-dispatch mismatches=%d", bad); goto cleanup; }
        nm_report("PASS texture-argument-binding checks=256 pixels=16x16 barrier=dispatch-to-blit elapsed_us=%.1f",
                  (nm_now_ns() - t0) / 1000.0);
        checks++;
        mt8_native_cmd_destroy(cmd); cmd = NULL;
        mt8_native_argtable_destroy(table); table = NULL;
        mt8_native_buffer_destroy(readback); readback = NULL;
        mt8_native_texture_destroy(texture); texture = NULL;

        /* 3. Native render pass: clear + one triangle on a private render target, then GPU copy to shared memory. */
        if (mt8_native_texture_create_2d(gpu, 32, 32, 1, MT8_NATIVE_PF_RGBA8_UNORM,
                                         MT8_NATIVE_USAGE_RENDER_TARGET | MT8_NATIVE_USAGE_SHADER_READ,
                                         MT8_NATIVE_STORAGE_PRIVATE, "selftest-render-target", &render_target, err, sizeof err) ||
            mt8_native_buffer_create(gpu, 32 * 32 * 4, MT8_NATIVE_STORAGE_SHARED, NULL, "selftest-render-readback", &readback, err, sizeof err)) {
            nm_report("FAIL render target/readback create: %s", err); goto cleanup;
        }
        if (mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err)) {
            nm_report("FAIL render cmd begin: %s", err); goto cleanup;
        }
        t0 = nm_now_ns();
        MT8NativeRenderEncoder renc = NULL;
        float clear[4] = {0, 0, 0, 0};
        if (mt8_native_render_begin(cmd, render_target, true, clear, &renc, err, sizeof err) ||
            mt8_native_render_set_pipeline(renc, render_pipe) ||
            mt8_native_render_write_timestamp(renc, ts_pool, 2, MT8_NATIVE_RENDER_STAGE_FRAGMENT, 1) ||
            mt8_native_render_draw(renc, 0, 3, 1) ||
            mt8_native_render_write_timestamp(renc, ts_pool, 3, MT8_NATIVE_RENDER_STAGE_FRAGMENT, 1)) {
            nm_report("FAIL render encode: %s", err); goto cleanup;
        }
        mt8_native_render_end(renc);
        if (mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
            mt8_native_compute_copy_texture_to_buffer(cenc, render_target, readback, 0, 32 * 4)) {
            nm_report("FAIL render readback encode: %s", err); goto cleanup;
        }
        mt8_native_compute_end(cenc);
        if (nm_cmd_commit_wait(cmd, fence, "render-pass")) goto cleanup;
        pixels = mt8_native_buffer_contents(readback);
        uint8_t *center = pixels + (16 * 32 + 16) * 4;
        int color_bad = abs((int)center[0] - 64) > 2 || abs((int)center[1] - 128) > 2 ||
                        abs((int)center[2] - 191) > 2 || center[3] != 255;
        if (color_bad) {
            nm_report("FAIL render-pass center=%u,%u,%u,%u expected~64,128,191,255",
                      center[0], center[1], center[2], center[3]); goto cleanup;
        }
        nm_report("PASS render-pass target=32x32 private center_rgba=%u,%u,%u,%u elapsed_us=%.1f",
                  center[0], center[1], center[2], center[3], (nm_now_ns() - t0) / 1000.0);
        checks++;


        /* 4. Native heap allocation + child buffer + descriptor bind + GPU consumption +
         * completion-based retirement while child and parent heap are destroyed in flight. */
        {
            MT8NativeRegistryStats st_before; mt8_native_registry_stats(gpu, &st_before);
            if (mt8_native_heap_create(gpu, 4u * 1024u * 1024u, MT8_NATIVE_STORAGE_SHARED, "selftest-heap",
                                       &heap, err, sizeof err) ||
                mt8_native_buffer_create_from_heap(heap, sizeof input, input, "selftest-heap-in",
                                                   &heap_buf, err, sizeof err) ||
                mt8_native_buffer_create(gpu, sizeof output, MT8_NATIVE_STORAGE_SHARED, output,
                                         "selftest-heap-out", &heap_out, err, sizeof err) ||
                mt8_native_argtable_create(gpu, 2, 0, 0, &table, err, sizeof err) ||
                mt8_native_argtable_set_buffer(table, 0, heap_buf, 0) ||
                mt8_native_argtable_set_buffer(table, 1, heap_out, 0)) {
                nm_report("FAIL heap lifecycle setup: %s", err); goto cleanup;
            }
            if (mt8_native_heap_used_bytes(heap) != sizeof input) {
                nm_report("FAIL heap used bytes=%llu expected=%zu", (unsigned long long)mt8_native_heap_used_bytes(heap), sizeof input); goto cleanup;
            }
            MT8NativeRegistryStats sv0, sv1; mt8_native_registry_stats(gpu, &sv0);
            int inv_rc = mt8_native_argtable_set_texture(table, 0, (MT8NativeTexture)heap_out);
            mt8_native_registry_stats(gpu, &sv1);
            if (inv_rc != -4 || sv1.rejected_invalid_handles <= sv0.rejected_invalid_handles ||
                mt8_native_resource_kind(heap_out) != MT8_NATIVE_RK_BUFFER ||
                mt8_native_resource_generation(heap_out) == 0 || mt8_native_resource_kind(table) != MT8_NATIVE_RK_ARGUMENT_TABLE) {
                nm_report("FAIL registry validation inv_rc=%d rejected=%llu/%llu kind_buf=%u kind_tbl=%u",
                          inv_rc, (unsigned long long)sv0.rejected_invalid_handles,
                          (unsigned long long)sv1.rejected_invalid_handles,
                          mt8_native_resource_kind(heap_out), mt8_native_resource_kind(table));
                goto cleanup;
            }
            if (mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err)) {
                nm_report("FAIL heap lifecycle cmd: %s", err); goto cleanup;
            }
            t0 = nm_now_ns();
            if (mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
                mt8_native_compute_set_pipeline(cenc, buffer_pipe) ||
                mt8_native_compute_set_args(cenc, table) ||
                mt8_native_compute_dispatch(cenc, 64, 1, 1, 32, 1, 1)) {
                nm_report("FAIL heap lifecycle encode: %s", err); goto cleanup;
            }
            /* Destroy argtable, heap child buffer and parent heap while command is in flight. */
            mt8_native_argtable_destroy(table); table = NULL;
            mt8_native_buffer_destroy(heap_buf); heap_buf = NULL;
            mt8_native_heap_destroy(heap); heap = NULL;
            MT8NativeRegistryStats st_pending; mt8_native_registry_stats(gpu, &st_pending);
            mt8_native_compute_end(cenc); cenc = NULL;
            if (nm_cmd_commit_wait(cmd, fence, "heap-buffer-dispatch")) goto cleanup;
            if (mt8_native_cmd_gpu_times(cmd, &gpu_start_s, &gpu_end_s)) {
                nm_report("FAIL heap lifecycle cmd gpu times unavailable"); goto cleanup;
            }
            uint32_t *hgot = mt8_native_buffer_contents(heap_out);
            int hbad = 0;
            for (uint32_t i = 0; i < 64; i++) if (hgot[i] != input[i] * 3u + 7u) hbad++;
            MT8NativeRegistryStats st_after; mt8_native_registry_stats(gpu, &st_after);
            if (hbad || st_pending.destroy_pending < st_before.destroy_pending + 2u ||
                st_after.destroy_pending != st_before.destroy_pending ||
                st_after.live_heaps != st_before.live_heaps) {
                nm_report("FAIL heap lifecycle mismatches=%d pending_before_destroy=%llu after=%llu live_heaps=%llu/%llu",
                          hbad, (unsigned long long)st_pending.destroy_pending,
                          (unsigned long long)st_after.destroy_pending,
                          (unsigned long long)st_before.live_heaps, (unsigned long long)st_after.live_heaps);
                goto cleanup;
            }
            nm_report("PASS heap-buffer-lifecycle allocation=MTLHeap checks=64 pending_observed=%llu destroy_pending_after=%llu retired_delta=%llu live_heaps_restored=1 elapsed_us=%.1f",
                      (unsigned long long)(st_pending.destroy_pending - st_before.destroy_pending),
                      (unsigned long long)st_after.destroy_pending,
                      (unsigned long long)(st_after.retired_total - st_before.retired_total),
                      (nm_now_ns() - t0) / 1000.0);
            checks++;
            mt8_native_cmd_destroy(cmd); cmd = NULL;
            mt8_native_argtable_destroy(table); table = NULL;
            mt8_native_buffer_destroy(heap_out); heap_out = NULL;
        }

        /* 5. Heap texture + texture view + sampler descriptor binding + GPU sampling +
         * dependency-chain completion retirement (table -> view -> parent texture -> heap). */
        {
            MT8NativeRegistryStats st_before; mt8_native_registry_stats(gpu, &st_before);
            if (mt8_native_heap_create(gpu, 4u * 1024u * 1024u, MT8_NATIVE_STORAGE_PRIVATE, "selftest-tex-heap",
                                       &pheap, err, sizeof err) ||
                mt8_native_texture_create_2d_from_heap(pheap, 8, 8, 1, MT8_NATIVE_PF_RGBA8_UNORM,
                                                       MT8_NATIVE_USAGE_SHADER_READ | MT8_NATIVE_USAGE_SHADER_WRITE,
                                                       "selftest-heap-texture", &heap_tex, err, sizeof err) ||
                mt8_native_texture_view_create(heap_tex, MT8_NATIVE_PF_RGBA8_UNORM, 0, 1, 0, 1,
                                               "selftest-texture-view", &view, err, sizeof err)) {
                nm_report("FAIL view/sampler setup: %s", err); goto cleanup;
            }
            uint32_t view_w = mt8_native_texture_view_width(view);
            uint32_t view_h = mt8_native_texture_view_height(view);
            MT8NativeSamplerDesc sd; memset(&sd, 0, sizeof sd);
            sd.min_filter = MT8_NATIVE_FILTER_NEAREST; sd.mag_filter = MT8_NATIVE_FILTER_NEAREST;
            sd.mip_filter = 0; sd.address_u = MT8_NATIVE_ADDRESS_CLAMP_TO_EDGE;
            sd.address_v = MT8_NATIVE_ADDRESS_CLAMP_TO_EDGE; sd.address_w = MT8_NATIVE_ADDRESS_CLAMP_TO_EDGE;
            sd.max_anisotropy = 1; sd.max_lod = 4.0f;
            if (mt8_native_sampler_create(gpu, &sd, "selftest-sampler", &sampler, err, sizeof err)) {
                nm_report("FAIL sampler create: %s", err); goto cleanup;
            }
            /* Write known color content via existing texture pipeline. */
            if (mt8_native_argtable_create(gpu, 0, 1, 0, &table, err, sizeof err) ||
                mt8_native_argtable_set_texture(table, 0, heap_tex) ||
                mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err)) {
                nm_report("FAIL heap texture write setup: %s", err); goto cleanup;
            }
            if (mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
                mt8_native_compute_set_pipeline(cenc, texture_pipe) ||
                mt8_native_compute_set_args(cenc, table) ||
                mt8_native_compute_dispatch(cenc, 8, 8, 1, 8, 8, 1)) {
                nm_report("FAIL heap texture write encode: %s", err); goto cleanup;
            }
            mt8_native_compute_end(cenc); cenc = NULL;
            t0 = nm_now_ns();
            if (nm_cmd_commit_wait(cmd, fence, "heap-texture-write")) goto cleanup;
            mt8_native_cmd_destroy(cmd); cmd = NULL;
            mt8_native_argtable_destroy(table); table = NULL;

            float zero4[16]; memset(zero4, 0, sizeof zero4);
            if (mt8_native_buffer_create(gpu, sizeof zero4, MT8_NATIVE_STORAGE_SHARED, zero4, "selftest-sample-out",
                                         &sample_out, err, sizeof err) ||
                mt8_native_argtable_create(gpu, 1, 1, 1, &sample_tbl, err, sizeof err) ||
                mt8_native_argtable_set_buffer(sample_tbl, 0, sample_out, 0) ||
                mt8_native_argtable_set_texture_view(sample_tbl, 0, view) ||
                mt8_native_argtable_set_sampler(sample_tbl, 0, sampler) ||
                mt8_native_cmd_create(gpu, &cmd, err, sizeof err) || mt8_native_cmd_begin(cmd, err, sizeof err)) {
                nm_report("FAIL sample view/sampler setup: %s", err); goto cleanup;
            }
            if (mt8_native_compute_begin(cmd, &cenc, err, sizeof err) ||
                mt8_native_compute_set_pipeline(cenc, sample_pipe) ||
                mt8_native_compute_set_args(cenc, sample_tbl) ||
                mt8_native_compute_dispatch(cenc, 1, 1, 1, 1, 1, 1)) {
                nm_report("FAIL sample view/sampler encode: %s", err); goto cleanup;
            }
            mt8_native_compute_end(cenc); cenc = NULL;
            /* Destroy argtable, view, sampler, parent texture and heap while command is in flight. */
            mt8_native_argtable_destroy(sample_tbl); sample_tbl = NULL;
            mt8_native_texture_view_destroy(view); view = NULL;
            mt8_native_sampler_destroy(sampler); sampler = NULL;
            mt8_native_texture_destroy(heap_tex); heap_tex = NULL;
            mt8_native_heap_destroy(pheap); pheap = NULL;
            if (nm_cmd_commit_wait(cmd, fence, "view-sampler-sample")) goto cleanup;
            float *sp = mt8_native_buffer_contents(sample_out);
            int sr = (int)lrintf(sp[0] * 255.0f), sg = (int)lrintf(sp[1] * 255.0f);
            int sb = (int)lrintf(sp[2] * 255.0f), sa = (int)lrintf(sp[3] * 255.0f);
            MT8NativeRegistryStats st_after; mt8_native_registry_stats(gpu, &st_after);
            if (abs(sr - 64) > 3 || abs(sg - 64) > 3 || abs(sb - 42) > 3 || abs(sa - 255) > 2 ||
                st_after.destroy_pending != st_before.destroy_pending ||
                st_after.live_heaps != st_before.live_heaps ||
                st_after.live_texture_views != st_before.live_texture_views ||
                st_after.live_samplers != st_before.live_samplers) {
                nm_report("FAIL view/sampler sample rgba=%d,%d,%d,%d expected~64,64,42,255 pending=%llu/%llu heaps=%llu/%llu",
                          sr, sg, sb, sa, (unsigned long long)st_after.destroy_pending,
                          (unsigned long long)st_before.destroy_pending,
                          (unsigned long long)st_after.live_heaps, (unsigned long long)st_before.live_heaps);
                goto cleanup;
            }
            nm_report("PASS texture-view-sampler-heap-binding view=%ux%u sampler=nearest sampled_rgba=%d,%d,%d,%d dependency_retire=1 destroy_pending_after=%llu retired_delta=%llu elapsed_us=%.1f",
                      view_w, view_h, sr, sg, sb, sa,
                      (unsigned long long)st_after.destroy_pending,
                      (unsigned long long)(st_after.retired_total - st_before.retired_total),
                      (nm_now_ns() - t0) / 1000.0);
            checks++;
            mt8_native_cmd_destroy(cmd); cmd = NULL;
            mt8_native_buffer_destroy(sample_out); sample_out = NULL;
        }

        /* 6. Genuine Metal 4 GPU execution timestamps: MTL4CounterHeap period, ordering,
         * availability/layout, partial, reset and wait semantics, plus feedback GPU times. */
        {
            uint64_t ts_hz = 0;
            double ts_period = mt8_native_gpu_timestamp_period_ns(gpu);
            if (mt8_native_gpu_timestamp_frequency(gpu, &ts_hz) || !ts_hz || ts_period <= 0.0) {
                nm_report("FAIL gpu timestamp frequency unavailable"); goto cleanup;
            }
            unsigned char tsv[4 * 16]; memset(tsv, 0, sizeof tsv);
            uint32_t vk = 0;
            int trc = mt8_native_timestamp_pool_get_results(ts_pool, 0, 4, sizeof tsv, tsv, 16,
                                            MT8_NATIVE_TIMESTAMP_64BIT | MT8_NATIVE_TIMESTAMP_WITH_AVAILABILITY | MT8_NATIVE_TIMESTAMP_WAIT, &vk);
            uint64_t tv[4] = {0,0,0,0}; uint32_t ta[4] = {0,0,0,0};
            for (int i = 0; i < 4; i++) {
                memcpy(&tv[i], tsv + i * 16, 8);
                memcpy(&ta[i], tsv + i * 16 + 8, 4);
            }
            if (trc || vk != 0 || ta[0] != 1 || ta[1] != 1 || ta[2] != 1 || ta[3] != 1 ||
                tv[1] < tv[0] || tv[3] < tv[2] || tv[0] == 0) {
                nm_report("FAIL gpu timestamps rc=%d vk=%u av=%u,%u,%u,%u ts=%llu,%llu,%llu,%llu",
                          trc, vk, ta[0], ta[1], ta[2], ta[3],
                          (unsigned long long)tv[0], (unsigned long long)tv[1],
                          (unsigned long long)tv[2], (unsigned long long)tv[3]);
                goto cleanup;
            }
            /* Reset one entry: 32-bit partial layout returns available old entry and unavailable reset entry. */
            if (mt8_native_timestamp_pool_reset(ts_pool, 1, 1)) { nm_report("FAIL timestamp reset"); goto cleanup; }
            unsigned char ts32[2 * 8]; memset(ts32, 0, sizeof ts32); vk = 0;
            trc = mt8_native_timestamp_pool_get_results(ts_pool, 0, 2, sizeof ts32, ts32, 8,
                                            MT8_NATIVE_TIMESTAMP_PARTIAL | MT8_NATIVE_TIMESTAMP_WITH_AVAILABILITY, &vk);
            uint32_t v0 = 0, a0 = 0, v1 = 0, a1 = 0;
            memcpy(&v0, ts32, 4); memcpy(&a0, ts32 + 4, 4); memcpy(&v1, ts32 + 8, 4); memcpy(&a1, ts32 + 12, 4);
            uint32_t vk_ready = 0, vk_wait = 0;
            int trc_ready = mt8_native_timestamp_pool_get_results(ts_pool, 1, 1, sizeof ts32, ts32, 0, MT8_NATIVE_TIMESTAMP_64BIT, &vk_ready);
            unsigned char ts64[16]; memset(ts64, 0, sizeof ts64);
            int trc_wait = mt8_native_timestamp_pool_get_results(ts_pool, 0, 1, sizeof ts64, ts64, 0, MT8_NATIVE_TIMESTAMP_64BIT | MT8_NATIVE_TIMESTAMP_WAIT, &vk_wait);
            uint64_t vw = 0; memcpy(&vw, ts64, 8);
            if (trc || vk != 0 || a0 != 1 || a1 != 0 || v1 != 0 || v0 != (uint32_t)tv[0] ||
                trc_ready || vk_ready != 1 || trc_wait || vk_wait != 0 || vw != tv[0] ||
                gpu_end_s < gpu_start_s || gpu_start_s <= 0.0) {
                nm_report("FAIL gpu timestamp layout/reset vk=%u a0=%u a1=%u v1=%u vk_ready=%u trc_ready=%d vk_wait=%u trc_wait=%d vw=%llu tv0=%llu gpu=%.6f/%.6f",
                          vk, a0, a1, v1, vk_ready, trc_ready, vk_wait, trc_wait,
                          (unsigned long long)vw, (unsigned long long)tv[0], gpu_start_s, gpu_end_s);
                goto cleanup;
            }
            MT8NativeRegistryStats st_final; mt8_native_registry_stats(gpu, &st_final);
            nm_report("PASS gpu-timestamp-counter-heap hz=%llu period_ns=%.4f avail=1 ordering=1 layout32=1 partial_reset=1 not_ready=1 wait=1 compute_delta_ticks=%lld render_delta_ticks=%lld feedback_delta_us=%.1f",
                      (unsigned long long)ts_hz, ts_period,
                      (long long)(tv[1] - tv[0]), (long long)(tv[3] - tv[2]),
                      (gpu_end_s - gpu_start_s) * 1e6);
            checks++;
            nm_report("PASS registry-authoritative bind_updates=%llu committed_commands=%llu retired_total=%llu live_total=%llu",
                      (unsigned long long)st_final.bind_updates, (unsigned long long)st_final.committed_commands,
                      (unsigned long long)st_final.retired_total, (unsigned long long)st_final.live_total);
            checks++;
        }

cleanup:
        if (cmd) mt8_native_cmd_destroy(cmd);
        if (sample_tbl) mt8_native_argtable_destroy(sample_tbl);
        if (view) mt8_native_texture_view_destroy(view);
        if (sampler) mt8_native_sampler_destroy(sampler);
        if (heap_tex) mt8_native_texture_destroy(heap_tex);
        if (heap_buf) mt8_native_buffer_destroy(heap_buf);
        if (heap_out) mt8_native_buffer_destroy(heap_out);
        if (sample_out) mt8_native_buffer_destroy(sample_out);
        if (heap) mt8_native_heap_destroy(heap);
        if (pheap) mt8_native_heap_destroy(pheap);
        if (sample_pipe) mt8_native_compute_pipeline_destroy(sample_pipe);
        if (aot_pipe) mt8_native_compute_pipeline_destroy(aot_pipe);
        if (ts_pool) mt8_native_timestamp_pool_destroy(ts_pool);
        if (table) mt8_native_argtable_destroy(table);
        if (in_buf) mt8_native_buffer_destroy(in_buf);
        if (out_buf) mt8_native_buffer_destroy(out_buf);
        if (readback) mt8_native_buffer_destroy(readback);
        if (texture) mt8_native_texture_destroy(texture);
        if (render_target) mt8_native_texture_destroy(render_target);
        if (buffer_pipe) mt8_native_compute_pipeline_destroy(buffer_pipe);
        if (texture_pipe) mt8_native_compute_pipeline_destroy(texture_pipe);
        if (render_pipe) mt8_native_render_pipeline_destroy(render_pipe);
        if (source_lib) mt8_native_shader_library_destroy(source_lib);
        if (aot_lib) mt8_native_shader_library_destroy(aot_lib);
        if (fence) mt8_native_fence_destroy(fence);
        if (gpu) mt8_native_gpu_destroy(gpu);
        int ok = checks >= 8 && !err[0];
        nm_report("selftest %s checks=%d", ok ? "PASS" : "FAIL", checks);
        return ok ? 0 : 2;
    }
}

void mt8_native_maybe_run_selftest(void) {
    static int ran;
    const char *enabled = getenv("MT8_NATIVE_METAL4_SELFTEST");
    if (ran || !enabled || !*enabled || !strcmp(enabled, "0")) return;
    ran = 1;
    @autoreleasepool {
        int rc = mt8_native_selftest_run();
        nm_report("startup-selftest rc=%d", rc);
        if (rc && getenv("MT8_NATIVE_METAL4_REQUIRE")) _exit(70);
    }
}
