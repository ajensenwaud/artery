#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// Handles are valid for one session. Input slots are reused only after artery_end.
typedef struct { uint64_t id, offset, size; } View;
static id<MTLDevice> device;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;
static id<MTLCommandBuffer> command;
static id<MTLComputeCommandEncoder> compute;
enum { MaxPipelines = 64 };
static id<MTLComputePipelineState> pipelines[MaxPipelines];
static NSMutableArray<id<MTLBuffer>> *storage;

uint64_t artery_time(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

#ifdef ARTERY_MATCHED
#include "../shared/meter.h"
#else
uint64_t artery_phase(uint32_t phase) { (void)phase; return artery_time(); }
#endif

uint8_t artery_open(void) {
    @autoreleasepool {
        if (device) return 0;
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
        NSError *error = nil;
        library = [device newLibraryWithURL:[dir URLByAppendingPathComponent:@"artery.metallib"] error:&error];
        if (!library || !queue || !device.hasUnifiedMemory) {
            NSLog(@"Metal initialisation failed: %@", error);
            return 0;
        }
        storage = [NSMutableArray new];
        return 1;
    }
}

void artery_close(void) {
    if (compute) [compute endEncoding];
    compute = nil;
    command = nil;
    for (NSUInteger i = 0; i < MaxPipelines; i++) pipelines[i] = nil;
    storage = nil;
    library = nil;
    queue = nil;
    device = nil;
}

static uint64_t keep(id<MTLBuffer> b) {
    if (!b || !storage) return 0;
    [storage addObject:b];
    return storage.count;
}

static id<MTLBuffer> resolve(const View *v) {
    if (!v->id || v->id > storage.count) return nil;
    id<MTLBuffer> b = storage[v->id-1];
    if (v->offset > b.length || v->size > b.length - v->offset) return nil;
    return b;
}

uint64_t artery_alloc(uint64_t bytes) {
    @autoreleasepool {
        if (!bytes || bytes > device.maxBufferLength) return 0;
        return keep([device newBufferWithLength:bytes options:MTLResourceStorageModeShared]);
    }
}

uint64_t artery_map(const void *path, size_t n, uint64_t *length) {
    @autoreleasepool {
        if (!n || memchr(path, 0, n)) return 0;
        NSString *name = [[NSString alloc] initWithBytes:path length:n encoding:NSUTF8StringEncoding];
        if (!name) return 0;
        int fd = open(name.fileSystemRepresentation, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return 0;
        struct stat st;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            (uint64_t)st.st_size > device.maxBufferLength) { close(fd); return 0; }
        const size_t page = getpagesize();
        size_t bytes = ((size_t)st.st_size + page - 1) & ~(page - 1);
        void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) return 0;
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared
            deallocator:^(void *addr, NSUInteger len) { munmap(addr, len); }];
        if (!b) { munmap(p, bytes); return 0; }
        *length = st.st_size;
        return keep(b);
    }
}

uint8_t artery_host_copy(const View *src, const View *dst) {
    id<MTLBuffer> from = resolve(src), to = resolve(dst);
    if (!from || !to || src->size != dst->size) return 0;
#ifdef ARTERY_MATCHED
    tracePair(1, src, dst);
#endif
    memmove((char *)to.contents + dst->offset, (const char *)from.contents + src->offset, src->size);
    return 1;
}

uint8_t artery_download(const View *v, void *data, size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = resolve(v);
        if (!b || bytes > v->size) return 0;
        memcpy(data, (const char *)b.contents + v->offset, bytes);
#ifdef ARTERY_MATCHED
        traceData(2, v, data, bytes);
#endif
        return 1;
    }
}

uint8_t artery_upload(const View *v, const void *data, size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> b = resolve(v);
        if (!b || bytes > v->size) return 0;
        memcpy((char *)b.contents + v->offset, data, bytes);
#ifdef ARTERY_MATCHED
        traceData(3, v, data, bytes);
#endif
        return 1;
    }
}

static void begin(void) {
    if (!command) command = [queue commandBuffer];
}

uint8_t artery_blit(const View *src, const View *dst, uint8_t zero) {
    @autoreleasepool {
        id<MTLBuffer> from = resolve(src), to = resolve(dst);
        if (!from || !to || src->size != dst->size) return 0;
#ifdef ARTERY_MATCHED
        tracePair(zero ? 4 : 5, src, dst);
#endif
        begin();
        if (compute) { [compute endEncoding]; compute = nil; }
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        if (!blit) return 0;
        if (zero) [blit fillBuffer:to range:NSMakeRange(dst->offset, dst->size) value:0];
        else [blit copyFromBuffer:from sourceOffset:src->offset toBuffer:to destinationOffset:dst->offset size:src->size];
        [blit endEncoding];
        return 1;
    }
}

uint8_t artery_pipeline(uint32_t slot, const void *key, size_t length) {
    @autoreleasepool {
        if (!key || !length || slot >= MaxPipelines || pipelines[slot]) return 0;
        NSString *name = [[NSString alloc] initWithBytes:key length:length encoding:NSUTF8StringEncoding];
        if (!name) return 0;
        NSError *error = nil;
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (fn) pipelines[slot] = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipelines[slot]) { NSLog(@"Cannot compile %@: %@", name, error); return 0; }
        return 1;
    }
}

uint8_t artery_dispatch(uint32_t slot, const View *views, size_t count,
                    const uint32_t *args, size_t nargs, uint64_t x, uint64_t y, uint64_t threads) {
    @autoreleasepool {
        if (slot >= MaxPipelines || !threads || !x || !y || count > 30 || nargs > 1024) return 0;
        id<MTLComputePipelineState> pipeline = pipelines[slot];
        if (threads > pipeline.maxTotalThreadsPerThreadgroup) return 0;
#ifdef ARTERY_MATCHED
        traceDispatch(slot, views, count, args, nargs, x, y, threads);
#endif
        begin();
        if (!compute) compute = [command computeCommandEncoder];
        if (!compute) return 0;
        [compute setComputePipelineState:pipeline];
        // storage retains all handles through command completion.
        __unsafe_unretained id<MTLBuffer> buffers[30];
        NSUInteger offsets[30];
        for (NSUInteger i = 0; i < count; i++) {
            id<MTLBuffer> b = resolve(&views[i]);
            if (!b || views[i].size == 0) return 0;
            buffers[i] = b;
            offsets[i] = views[i].offset;
        }
        [compute setBuffers:buffers offsets:offsets withRange:NSMakeRange(0, count)];
        if (nargs) [compute setBytes:args length:nargs*sizeof(*args) atIndex:30];
        [compute dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

uint8_t artery_end(uint8_t submit) {
    @autoreleasepool {
        if (compute) { [compute endEncoding]; compute = nil; }
        BOOL ok = YES;
        if (command && submit) {
#ifdef ARTERY_MATCHED
            uint64_t submitted = artery_time();
#endif
            [command commit];
            [command waitUntilCompleted];
#ifdef ARTERY_MATCHED
            recordCommand(command, artery_time() - submitted);
#endif
            ok = command.status == MTLCommandBufferStatusCompleted;
            if (!ok) NSLog(@"Metal command failed: %@", command.error);
        }
        command = nil;
        return ok;
    }
}
