// ufsm get URL OUT: one object over store.c's HTTP path into a file, for kits that run where there is no curl (the microc hostfs image:
// fetchsegs.sh-type downloads). The URL's directory is the store root and its last component the key; the object is read in 64 MB
// ranges (store_read: retries, rate limits and bearer as every store read) into OUT.part, renamed to OUT when whole; a response with no
// size (chunked / close-delimited: GitHub archives) is streamed whole instead (store_stream, a retry restarts it). No chunk cache
// (UFSM_HTTP_CACHE is zarr3's, not touched here). A local path works too (a copy). --bearer TOKEN / UFSM_BEARER: Authorization.
// Exit 0 done, 1 failed, 2 usage.
#include "store.h"
#include "optcheck.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 4; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}

static double now_get(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int cmd_get(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: ufsm get URL OUT [--bearer TOKEN] [--quiet 1]   one object (http(s) or a path) into the file OUT\n"); return 2; }
    const char *url = argv[2], *out = argv[3], *bearer = opt(argc, argv, "--bearer", getenv("UFSM_BEARER"));
    const int quiet = opt_atoi("--quiet", opt(argc, argv, "--quiet", "0"));
    const char *slash = strrchr(url, '/');
    if (!slash || !slash[1] || (strstr(url, "://") && slash < strstr(url, "://") + 3)) { fprintf(stderr, "get: %s: no object name after the last '/'\n", url); return 2; }
    char root[4096]; const size_t rl = (size_t)(slash - url);
    if (rl == 0) snprintf(root, sizeof root, "/"); else if (rl >= sizeof root) { fprintf(stderr, "get: URL too long\n"); return 2; } else { memcpy(root, url, rl); root[rl] = 0; }
    const char *key = slash + 1;
    store_global_init();
    store *s = store_open(root);
    if (!s) { fprintf(stderr, "get: cannot open %s\n", root); return 1; }
    if (bearer && *bearer) store_set_bearer(s, bearer);
    const int64_t size = store_size(s, key);
    if (size == -1 && strstr(url, "://")) {   /* (no size: a chunked / close-delimited response, e.g. a GitHub archive: stream it whole) */
        char part[4200]; snprintf(part, sizeof part, "%s.part", out);
        FILE *f = fopen(part, "wb");
        if (!f) { perror(part); store_close(s); return 1; }
        if (!quiet) fprintf(stderr, "get: %s: no size, streaming the whole response\n", url);
        const double t0 = now_get();
        const int64_t n = store_stream(s, key, f);
        const int bad = fclose(f) != 0;
        store_close(s);
        if (n < 0 || bad) { fprintf(stderr, "get: %s: %s (HTTP %ld)\n", url, n == -2 ? "not found" : "streamed read failed", store_last_status()); unlink(part); return 1; }
        if (rename(part, out) != 0) { perror(out); unlink(part); return 1; }
        const double dt = now_get() - t0;
        if (!quiet) fprintf(stderr, "get: %s -> %s: %lld bytes in %.1f s (%.1f MB/s, streamed)\n", url, out, (long long)n, dt, dt > 0 ? (double)n / 1e6 / dt : 0.0);
        return 0;
    }
    if (size < 0) { fprintf(stderr, "get: %s: %s (HTTP %ld)\n", url, size == -2 ? "not found" : "cannot read", store_last_status()); store_close(s); return 1; }
    char part[4200]; snprintf(part, sizeof part, "%s.part", out);
    FILE *f = fopen(part, "wb");
    if (!f) { perror(part); store_close(s); return 1; }
    const int64_t CH = (int64_t)64 << 20;
    uint8_t *buf = malloc((size_t)(size < CH ? (size ? size : 1) : CH));
    if (!buf) { fprintf(stderr, "get: out of memory\n"); fclose(f); store_close(s); return 1; }
    const double t0 = now_get(); int rc = 0;
    for (int64_t off = 0; off < size; off += CH) {
        const int64_t n = size - off < CH ? size - off : CH;
        if (store_read(s, key, off, n, buf) != n) { fprintf(stderr, "get: %s: read failed at %lld of %lld bytes (HTTP %ld)\n", url, (long long)off, (long long)size, store_last_status()); rc = 1; break; }
        if (fwrite(buf, 1, (size_t)n, f) != (size_t)n) { perror(part); rc = 1; break; }
        if (!quiet && size > CH) fprintf(stderr, "\rget: %lld / %lld MB", (long long)((off + n) >> 20), (long long)(size >> 20));
    }
    free(buf);
    if (fclose(f) != 0 && !rc) { perror(part); rc = 1; }
    store_close(s);
    if (rc) { unlink(part); return 1; }
    if (rename(part, out) != 0) { perror(out); unlink(part); return 1; }
    const double dt = now_get() - t0;
    if (!quiet) fprintf(stderr, "%sget: %s -> %s: %lld bytes in %.1f s (%.1f MB/s)\n", size > CH ? "\n" : "", url, out, (long long)size, dt, dt > 0 ? (double)size / 1e6 / dt : 0.0);
    return 0;
}
