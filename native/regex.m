#import <Foundation/Foundation.h>

// NSRegularExpression uses UTF-16 indices. Return UTF-8 byte lengths, or zero
// if the pattern failed to partition the entire input into nonempty matches.
uint64_t artery_regex_split(const uint8_t *pattern, size_t pattern_len,
                        const uint8_t *input, size_t input_len,
                        uint64_t *lengths, size_t capacity) {
    @autoreleasepool {
        NSString *source = [[NSString alloc] initWithBytes:input length:input_len
                                                  encoding:NSUTF8StringEncoding];
        NSString *expr = [[NSString alloc] initWithBytes:pattern length:pattern_len
                                                encoding:NSUTF8StringEncoding];
        if (!source || !expr) return 0;
        // NSString consumes an initial UTF-8 BOM. Here it is text, not metadata.
        if (input_len >= 3 && memcmp(input, "\xEF\xBB\xBF", 3) == 0 &&
            [source lengthOfBytesUsingEncoding:NSUTF8StringEncoding] != input_len) {
            source = [@"\uFEFF" stringByAppendingString:source];
        }
        NSRegularExpression *regex = [NSRegularExpression regularExpressionWithPattern:expr
                                                                               options:0 error:NULL];
        if (!regex) return 0;
        __block NSUInteger offset = 0, count = 0;
        [regex enumerateMatchesInString:source options:0 range:NSMakeRange(0, source.length)
                             usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
            if (!match || (flags & NSMatchingInternalError)) {
                *stop = YES;
                return;
            }
            NSRange r = match.range;
            if (!r.length || r.location != offset || count >= capacity) {
                *stop = YES;
                return;
            }
            CFIndex bytes = 0;
            CFStringGetBytes((__bridge CFStringRef)source, CFRangeMake(r.location, r.length),
                             kCFStringEncodingUTF8, 0, false, NULL, 0, &bytes);
            lengths[count++] = bytes;
            offset = NSMaxRange(r);
        }];
        return offset == source.length ? count : 0;
    }
}
