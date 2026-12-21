/* Behavioural stand-in for bob_optix.so. It follows the session rules in scene.h
 * (one open session, device and PTX pinned, input errors keep the handle, GPU
 * errors drop it; width 17 fails like an input error, 13 like a launch) so tests can drive bob_gpu.py through real ctypes calls
 * without a GPU. It proves nothing about CUDA or OptiX. Set STUB_LOG to a file
 * to record init, frame and close events, and STUB_CLOSE_FAIL=1 to refuse close. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char device[128];
    char error[2048];
    float init_ms, build_ms, trace_ms, denoise_ms, copy_ms;
    int major, minor, ordinal;
} Stats;

static void *active;
static unsigned active_ordinal;
static char *active_ptx;
static unsigned active_ptx_size;

static void note(const char *fmt, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e) {
    const char *path = getenv("STUB_LOG");
    FILE *f = path ? fopen(path, "a") : NULL;
    if (!f) return;
    fprintf(f, fmt, a, b, c, d, e);
    fputc('\n', f);
    fclose(f);
}

static int fail(Stats *s, const char *msg) {
    snprintf(s->error, sizeof(s->error), "%s", msg);
    return 1;
}

static void drop(void) {
    free(active);
    free(active_ptx);
    active = NULL;
    active_ptx = NULL;
}

int bob_optix_close_v1(void **session) {
    if (!session) return 1;
    if (!*session) return 0;
    if (*session != active || getenv("STUB_CLOSE_FAIL")) return 1;
    note("close", 0, 0, 0, 0, 0);
    drop();
    *session = NULL;
    return 0;
}

int bob_optix_render_frame_v1(void **session, const char *ptx, unsigned ptx_size,
                              const float *vertices, const float *normals, const unsigned *ids,
                              unsigned ntris, const float *materials, unsigned nmats,
                              const float *lights, unsigned nlights, const float *scene,
                              unsigned width, unsigned height, unsigned samples, unsigned bounces,
                              unsigned seed, unsigned denoise, unsigned ordinal, float *image,
                              Stats *stats) {
    memset(stats, 0, sizeof(*stats));
    stats->ordinal = -1;
    if (!session) return fail(stats, "stub requires a session");
    if (ordinal >= 2) return fail(stats, "Invalid CUDA device ordinal");
    if (active) {
        if (*session != active) return fail(stats, "An OptiX session is already open");
        if (ordinal != active_ordinal || ptx_size != active_ptx_size ||
            memcmp(ptx, active_ptx, ptx_size))
            return fail(stats, "Close the OptiX session before changing device or PTX");
    } else {
        if (*session) return fail(stats, "Invalid OptiX session handle");
        note("init %u", ordinal, 0, 0, 0, 0);
        active = malloc(1);
        active_ptx = malloc(ptx_size);
        memcpy(active_ptx, ptx, ptx_size);
        active_ptx_size = ptx_size;
        active_ordinal = ordinal;
        *session = active;
        stats->init_ms = 5;
    }
    snprintf(stats->device, sizeof(stats->device), "STUB GPU %u", ordinal);
    stats->ordinal = (int)ordinal;
    if (width == 17) return fail(stats, "stub rejected the frame"); /* keeps the session */
    if (width == 13) { /* a launch failure destroys the session */
        note("gpu_error", 0, 0, 0, 0, 0);
        drop();
        *session = NULL;
        return fail(stats, "stub launch failure");
    }
    uint32_t h = 2166136261u;
    const unsigned char *bytes = (const unsigned char *)vertices;
    for (size_t i = 0; i < (size_t)ntris * 36; i++) h = (h ^ bytes[i]) * 16777619u;
    h = (h ^ seed) * 16777619u;
    for (unsigned y = 0; y < height; y++)
        for (unsigned x = 0; x < width; x++) {
            float *p = image + 4 * ((size_t)y * width + x);
            p[0] = (float)((h + x * 3 + y) & 255);
            p[1] = (float)((h / 7 + y * 5) & 255);
            p[2] = (float)((h / 13 + x) & 255);
            p[3] = 255.0f;
        }
    stats->trace_ms = 1;
    note("frame ntris=%u w=%u h=%u hash=%08x", ntris, width, height, h, 0);
    return 0;
}
