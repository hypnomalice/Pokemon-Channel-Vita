#include <stdio.h>
#include <stdlib.h>
#include <psp2/io/stat.h>

#define POKECHAN_PGO_DIR "ux0:data/pokechan/pgo"

/* VitaSDK provides these GCC entry points in libgcov without gcov.h. */
struct gcov_info;
void __gcov_info_to_gcda(const struct gcov_info *, void (*)(const char *, void *),
                         void (*)(const void *, unsigned, void *),
                         void *(*)(unsigned, void *), void *);
void __gcov_filename_to_gcfn(const char *, void (*)(const void *, unsigned, void *), void *);

extern const struct gcov_info *const __gcov_info_start[];
extern const struct gcov_info *const __gcov_info_end[];

typedef struct {
    FILE *file;
    unsigned bytes;
    int failed;
} ProfileStream;

static void profile_write(const void *data, unsigned bytes, void *context)
{
    ProfileStream *stream = (ProfileStream *)context;
    if (stream->failed) return;
    if (fwrite(data, 1, bytes, stream->file) != bytes) stream->failed = 1;
    else stream->bytes += bytes;
}

static void profile_filename(const char *name, void *context)
{
    __gcov_filename_to_gcfn(name, profile_write, context);
}

static void *profile_allocate(unsigned bytes, void *context)
{
    (void)context;
    return malloc(bytes);
}

void pokechan_pgo_checkpoint(unsigned stage)
{
    static unsigned last_exported_stage = 0;
    if (stage == last_exported_stage) return;
    sceIoMkdir(POKECHAN_PGO_DIR, 0777);
    char path[96], partial[96];
    snprintf(path, sizeof path, POKECHAN_PGO_DIR "/%03u.gcov", stage);
    snprintf(partial, sizeof partial, POKECHAN_PGO_DIR "/%03u.partial", stage);
    ProfileStream stream = { .file = fopen(partial, "wb"), .bytes = 0, .failed = 0 };
    unsigned objects = 0;
    if (stream.file) {
        static char buffer[32 * 1024];
        setvbuf(stream.file, buffer, _IOFBF, sizeof buffer);
        for (const struct gcov_info *const *info = __gcov_info_start;
             info != __gcov_info_end && !stream.failed; ++info) {
            __gcov_info_to_gcda(*info, profile_filename, profile_write, profile_allocate, &stream);
            ++objects;
        }
        if (fclose(stream.file) != 0 || !stream.bytes)
            stream.failed = 1;
        if (!stream.failed && rename(partial, path) != 0)
            stream.failed = 1;
    } else {
        stream.failed = 1;
    }
    if (stream.failed) remove(partial);
    if (!stream.failed) last_exported_stage = stage;
    fprintf(stderr, "[pgo] stage=%u objects=%u bytes=%u status=%s\n",
            stage, objects, stream.bytes, stream.failed ? "failed" : "ready");
}
