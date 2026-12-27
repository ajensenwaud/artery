#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Synchronous standalone checkpoint diagnostic, not the inference command queue.
uint8_t bf_lookup(const uint8_t *rows, size_t bytes, uint8_t *out, size_t size) {
    if (!bytes || bytes % 2176 || bytes / 2176 > 248320 || size != bytes / 2176 * 4096) return 2;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 3;
        NSURL *dir = NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent;
        NSURL *url = [dir URLByAppendingPathComponent:@"lookup.metallib"];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"lookup"];
        if (!fn) {
            NSLog(@"Cannot load lookup from %@: %@", url, error);
            return 4;
        }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            NSLog(@"Metal pipeline: %@", error);
            return 5;
        }
        id<MTLBuffer> input = [device newBufferWithBytes:rows length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (!input || !output || !encoder) return 6;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input offset:0 atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(size / 2, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"Metal execution: %@", commands.error);
            return 7;
        }
        memcpy(out, output.contents, size);
        return 0;
    }
}
