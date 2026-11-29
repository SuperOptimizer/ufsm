/* ufsm annot-import: the winding annotator's marks (claude.ai artifact db, exported per collection to DB_DIR/{umbilicus,marks}/*.json)
   as count-field constraints in a fit-field set's frame (annot-20261128, lead 11-28).
   ufsm annot-import DB_DIR SCROLL FIELDS OUT --ref MODEL [--gate-thr 0.5] | --no-gate 1  [--um U] [--unsure-w 0.5] [--pins 1 --dir D [--w-off O]] [--slice ID]
   The gate (default, lead 11-28): each ray step is checked against the current ref (a count-field model of FIELDS): its residual
   W(b) - W(a) + dir (theta_b - theta_a - dtheta) / 2 pi - 1 (annot-check's); |res| >= --gate-thr is held out of pairs.f32 and listed in
   OUT/review.json (mark id, step, ref turns, hand turns) for the annotator's review. Traces and links go in ungated. The first 1667
   rays (level-1 tiles) counted 27 turns where the GT has 34; imposed ungated at --anchor-w 100 they cost 2 of 5 GT spans (DESIGN).
   The db (level-0 voxels of the mark's volume, x / y in the slice at z):
     umbilicus  one doc per slice {x, y, z, scroll}: the axis point at that z
     marks      kind "ray": origin (the umbilicus) and pts [[x, y], ..] at z, each point the next sheet outward (W + 1 per point; w a
                number: the absolute winding of the first point, else null); "trace": pts along one sheet (W equal); "link": a, b and
                dk = W(b) - W(a) (0: the same sheet); unsure / note / scroll / volume / z / slice
   Output (box-local native coordinates, the FIELDS set's origin and voxel size; count-field --anchor-pairs / --anchor-pins records):
     OUT/pairs.f32   za ya xa zb yb xb dW n: ray steps dW = +1, trace steps 0, links dk; n = 1, --unsure-w for unsure marks
                     (count-field's row weight is --anchor-w x min(n, --anchor-ncap); its target U(b) - U(a) = dW + dir dtheta / 2 pi)
     OUT/pins.f32    z y x U' n (only with --pins 1): marks with a number w, U' = W + O + dir theta / 2 pi around the FIELDS axis. The
                     annotator's w has its own gauge (r3-z33365's two rays both start at w 1 at radii 4.5 and 3.0 mm), so pins are opt-in
     OUT/axisfix.txt z y x per umbilicus doc (count-field --axis-fix)
     OUT/annot.json  counts, per umbilicus its offset from the FIELDS axis (native voxels, mm)
   The volume's voxel size is parsed from the mark's "volume" ("...-2.399um-..."), else --um, else 2.399 with a DEFAULTED: line. */
#include "json.h"
#include "optcheck.h"
#include "fit.h"
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *an_opt(int argc, char **argv, const char *name, const char *dflt) {
    for (int i = 5; i + 1 < argc; i++) if (!strcmp(argv[i], opt_n(name))) return argv[i + 1];
    return dflt;
}

static json *an_load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return nullptr;
    fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *t = malloc(n > 0 ? (size_t)n : 1); json *j = nullptr;
    if (t && n > 0 && fread(t, 1, (size_t)n, f) == (size_t)n) j = json_parse(t, (size_t)n);
    free(t); fclose(f); return j;
}

/* the volume's voxel size from its name: the number before "um" in "...-2.399um-..." (0: none) */
static double an_vol_um(const char *v) {
    if (!v) return 0;
    for (const char *s = strstr(v, "um"); s; s = strstr(s + 1, "um")) {
        const char *b = s; while (b > v && ((b[-1] >= '0' && b[-1] <= '9') || b[-1] == '.')) b--;
        if (b < s) { const double u = atof(b); if (u > 0.05 && u < 100) return u; }
    }
    return 0;
}

typedef struct { double org[3], um; int na, D, H, W, h; float *cy, *cx; } an_frame;

static int an_fields(const char *dir, an_frame *F) {
    char p[4096]; snprintf(p, sizeof p, "%s/fields.json", dir); json *j = an_load(p);
    if (!j) { fprintf(stderr, "annot-import: cannot read %s\n", p); return 1; }
    const json *o = json_get(j, "origin"), *s = json_get(j, "shape"), *ax = json_get(j, "axis");
    F->h = (int)json_num(json_get(j, "h"), 0); F->um = json_num(json_get(j, "um"), 0);
    if (!o || !s || o->n != 3 || s->n != 3 || F->h < 1 || !(F->um > 0)) { fprintf(stderr, "annot-import: %s lacks origin / shape / h / um\n", p); json_free(j); return 1; }
    for (int k = 0; k < 3; k++) F->org[k] = json_num(json_at(o, k), 0);
    F->D = (int)json_num(json_at(s, 0), 0); F->H = (int)json_num(json_at(s, 1), 0); F->W = (int)json_num(json_at(s, 2), 0);
    F->na = ax ? (int)ax->n : 0; F->cy = malloc((F->na ? F->na : 1) * sizeof(float)); F->cx = malloc((F->na ? F->na : 1) * sizeof(float));
    for (int i = 0; i < F->na; i++) { F->cy[i] = (float)json_num(json_at(json_at(ax, i), 0), 0); F->cx[i] = (float)json_num(json_at(json_at(ax, i), 1), 0); }
    json_free(j);
    if (!F->na) { fprintf(stderr, "annot-import: %s has no axis table\n", p); return 1; }
    return 0;
}

static void an_axis(const an_frame *F, double z, double *cy, double *cx) {
    if (z <= 0) { *cy = F->cy[0]; *cx = F->cx[0]; return; }
    if (z >= F->na - 1) { *cy = F->cy[F->na - 1]; *cx = F->cx[F->na - 1]; return; }
    const int i = (int)z; const double t = z - i;
    *cy = F->cy[i] + t * (F->cy[i + 1] - F->cy[i]); *cx = F->cx[i] + t * (F->cx[i + 1] - F->cx[i]);
}

/* level-0 (x, y, z) of a volume with voxel um0 -> box-local native (z, y, x); 0 when outside the box */
static int an_map(const an_frame *F, double um0, double x, double y, double z, double q[3]) {
    const double s = um0 / F->um; q[0] = z * s - F->org[0]; q[1] = y * s - F->org[1]; q[2] = x * s - F->org[2];
    return q[0] >= 0 && q[0] <= (double)F->D * F->h && q[1] >= 0 && q[1] <= (double)F->H * F->h && q[2] >= 0 && q[2] <= (double)F->W * F->h;
}

static int an_xy(const json *p, double *x, double *y) {
    if (!p || p->type != J_ARR || p->n < 2) return 0;
    *x = json_num(json_at(p, 0), NAN); *y = json_num(json_at(p, 1), NAN); return *x == *x && *y == *y;
}

/* the ref's W at a box-local native point and theta around the ref's own axis table */
static double an_refW(const fit_model *m, const double q[3], double *th) {
    const int na = (int)(m->D * m->h) + 1; double z = q[0], cy, cx;
    if (z <= 0) { cy = m->cy[0]; cx = m->cx[0]; } else if (z >= na - 1) { cy = m->cy[na - 1]; cx = m->cx[na - 1]; }
    else { const int i = (int)z; const double t = z - i; cy = m->cy[i] + t * (m->cy[i + 1] - m->cy[i]); cx = m->cx[i] + t * (m->cx[i + 1] - m->cx[i]); }
    *th = atan2(q[1] - cy, q[2] - cx); return fit_W(m, q[0], q[1], q[2]);
}

typedef struct { char **name; int n, cap; } an_list;
static int an_cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static an_list an_dir(const char *dir) {   /* the *.json of dir, sorted (reproducible record order) */
    an_list L = {0}; DIR *d = opendir(dir); if (!d) return L;
    for (struct dirent *e; (e = readdir(d));) {
        const size_t n = strlen(e->d_name); if (n < 6 || strcmp(e->d_name + n - 5, ".json")) continue;
        if (L.n == L.cap) { L.cap = L.cap ? 2 * L.cap : 64; L.name = realloc(L.name, L.cap * sizeof *L.name); }
        L.name[L.n++] = strdup(e->d_name);
    }
    closedir(d); if (L.n) qsort(L.name, L.n, sizeof *L.name, an_cmp); return L;
}
static void an_list_free(an_list *L) { for (int i = 0; i < L->n; i++) free(L->name[i]); free(L->name); }

typedef struct { char slice[128]; double x, y, z; } an_umb;

int cmd_annot_import(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: ufsm annot-import DB_DIR SCROLL FIELDS OUT --ref MODEL [--gate-thr 0.5] | --no-gate 1 [--um U] [--unsure-w 0.5] [--pins 1 --dir D [--w-off O]] [--slice ID]\n"
                        "  the winding annotator's marks as count-field --anchor-pairs / --anchor-pins / --axis-fix files in FIELDS' frame\n");
        return 2;
    }
    const char *db = argv[2], *scroll = argv[3], *fields = argv[4], *out = argv[5];
    const double um_opt = opt_atof("--um", an_opt(argc, argv, "--um", "0")), unsure_w = opt_atof("--unsure-w", an_opt(argc, argv, "--unsure-w", "0.5"));
    const int pins = opt_atoi("--pins", an_opt(argc, argv, "--pins", "0")), dir = opt_atoi("--dir", an_opt(argc, argv, "--dir", "0"));
    const int nogate = opt_atoi("--no-gate", an_opt(argc, argv, "--no-gate", "0")); const double gthr = opt_atof("--gate-thr", an_opt(argc, argv, "--gate-thr", "0.5"));
    const char *refp = an_opt(argc, argv, "--ref", "");
    if (!nogate && !*refp) { fprintf(stderr, "annot-import: the ray steps are gated against the current ref: pass --ref MODEL (count-field --model of FIELDS), or --no-gate 1\n"); return 2; }
    fit_model *ref = nogate ? nullptr : fit_load(refp); if (!nogate && !ref) { fprintf(stderr, "annot-import: cannot load --ref %s\n", refp); return 1; }
    const double woff = opt_atof("--w-off", an_opt(argc, argv, "--w-off", "0")); const char *only = an_opt(argc, argv, "--slice", "");
    if (pins && dir != 1 && dir != -1) { fprintf(stderr, "annot-import: --pins 1 needs --dir 1 or -1 (U' = W + dir theta / 2 pi)\n"); return 2; }
    an_frame F = {0}; if (an_fields(fields, &F)) return 1;
    if (mkdir(out, 0775) && errno != EEXIST) { fprintf(stderr, "annot-import: cannot create %s\n", out); return 1; }
    char p[4096]; int defaulted_um = 0; double um_seen = 0;
    /* the umbilicus docs */
    an_umb *U = nullptr; int nu = 0; snprintf(p, sizeof p, "%s/umbilicus", db); an_list Lu = an_dir(p);
    U = calloc(Lu.n ? Lu.n : 1, sizeof *U);
    for (int i = 0; i < Lu.n; i++) {
        snprintf(p, sizeof p, "%s/umbilicus/%s", db, Lu.name[i]); json *j = an_load(p); if (!j) { fprintf(stderr, "annot-import: cannot parse %s\n", p); continue; }
        const char *sc = json_str(json_get(j, "scroll"), "");
        if (!strcmp(sc, scroll)) {
            an_umb *u = &U[nu]; const size_t n = strlen(Lu.name[i]) - 5; snprintf(u->slice, sizeof u->slice, "%.*s", (int)(n < 127 ? n : 127), Lu.name[i]);
            u->x = json_num(json_get(j, "x"), NAN); u->y = json_num(json_get(j, "y"), NAN); u->z = json_num(json_get(j, "z"), NAN);
            if (u->x == u->x && u->y == u->y && u->z == u->z && (!*only || !strcmp(only, u->slice))) nu++;
        }
        json_free(j);
    }
    an_list_free(&Lu);
    /* the marks */
    snprintf(p, sizeof p, "%s/pairs.f32", out); FILE *fp = fopen(p, "wb");
    snprintf(p, sizeof p, "%s/pins.f32", out); FILE *fi = pins ? fopen(p, "wb") : nullptr;
    if (!fp || (pins && !fi)) { fprintf(stderr, "annot-import: cannot write into %s\n", out); return 1; }
    snprintf(p, sizeof p, "%s/review.json", out); FILE *fr = fopen(p, "w"); if (!fr) { fprintf(stderr, "annot-import: cannot write %s\n", p); return 1; }
    fprintf(fr, "{\"scroll\": \"%s\", \"ref\": \"%s\", \"gate_thr\": %g, \"held\": [", scroll, nogate ? "" : refp, nogate ? 0 : gthr);
    int nheld = 0, ngated = 0;
    int nmark[3] = {0, 0, 0}, npair = 0, npin = 0, nout = 0, nnoz = 0, ninward = 0, nother = 0, nunsure = 0;
    snprintf(p, sizeof p, "%s/marks", db); an_list Lm = an_dir(p);
    for (int i = 0; i < Lm.n; i++) {
        snprintf(p, sizeof p, "%s/marks/%s", db, Lm.name[i]); json *j = an_load(p); if (!j) { fprintf(stderr, "annot-import: cannot parse %s\n", p); continue; }
        const char *kind = json_str(json_get(j, "kind"), ""), *sl = json_str(json_get(j, "slice"), "");
        if (strcmp(json_str(json_get(j, "scroll"), ""), scroll) || (*only && strcmp(only, sl))) { nother++; json_free(j); continue; }
        double um0 = an_vol_um(json_str(json_get(j, "volume"), nullptr));
        if (!(um0 > 0)) { um0 = um_opt > 0 ? um_opt : 2.399; if (!(um_opt > 0)) defaulted_um++; } else if (!(um_seen > 0)) um_seen = um0;
        double z = json_num(json_get(j, "z"), NAN);
        if (!(z == z)) for (int k = 0; k < nu; k++) if (!strcmp(U[k].slice, sl)) z = U[k].z;
        if (!(z == z)) { nnoz++; json_free(j); continue; }
        const int uns = json_num(json_get(j, "unsure"), 0) != 0; const float wn = (float)(uns ? unsure_w : 1.0); nunsure += uns;
        const json *wj = json_get(j, "w"); const int wabs = wj && wj->type == J_NUM; const double w0 = wabs ? wj->num : 0;
        const int ray = !strcmp(kind, "ray"), trace = !strcmp(kind, "trace"), link = !strcmp(kind, "link");
        if (ray || trace) {
            nmark[ray ? 0 : 1]++;
            const json *pts = json_get(j, "pts"); double org[2] = {NAN, NAN}; an_xy(json_get(j, "origin"), &org[0], &org[1]);
            double qp[3] = {0, 0, 0}; int havep = 0; double rp = -1; size_t kp = 0;
            for (size_t k = 0; pts && k < pts->n; k++) {
                double x, y, q[3]; if (!an_xy(json_at(pts, k), &x, &y)) continue;
                const int in = an_map(&F, um0, x, y, z, q);
                if (ray && org[0] == org[0]) { const double r = hypot(x - org[0], y - org[1]); if (r <= rp) ninward++; rp = r; }
                if (!in) { nout++; havep = 0; continue; }   /* (a step is only written between two points inside the box) */
                if (havep) {
                    const float rec[8] = {(float)qp[0], (float)qp[1], (float)qp[2], (float)q[0], (float)q[1], (float)q[2], ray ? 1.0f : 0.0f, wn}; int keep = 1;
                    if (ray && ref) {
                        double ta, tb; const double wa = an_refW(ref, qp, &ta), wb = an_refW(ref, q, &tb); double dt = tb - ta; dt -= 2 * M_PI * floor((dt + M_PI) / (2 * M_PI));
                        const double turns = wb - wa + ref->dir * (tb - ta - dt) / (2 * M_PI); ngated++;
                        if (!(fabs(turns - 1) < gthr)) {
                            keep = 0; const size_t ln = strlen(Lm.name[i]) - 5;
                            json_fprintf(fr, "%s\n  {\"mark\": \"%.*s\", \"slice\": \"%s\", \"step\": %zu, \"from\": %zu, \"to\": %zu, \"ref_turns\": %.3f, \"hand_turns\": 1}",
                                         nheld++ ? "," : "", (int)ln, Lm.name[i], sl, k - 1, kp, k, turns);
                        }
                    }
                    if (keep) { fwrite(rec, 4, 8, fp); npair++; }
                }
                if (fi && wabs) {
                    double cy, cx; an_axis(&F, q[0], &cy, &cx); const double th = atan2(q[1] - cy, q[2] - cx);
                    const float rec[5] = {(float)q[0], (float)q[1], (float)q[2], (float)(w0 + (ray ? (double)k : 0) + woff + dir * th / (2 * M_PI)), wn}; fwrite(rec, 4, 5, fi); npin++;
                }
                memcpy(qp, q, sizeof q); havep = 1; kp = k;
            }
        } else if (link) {
            nmark[2]++;
            double xa, ya, xb, yb, qa[3], qb[3]; const json *dk = json_get(j, "dk");
            if (!an_xy(json_get(j, "a"), &xa, &ya) || !an_xy(json_get(j, "b"), &xb, &yb) || !dk || dk->type != J_NUM) { fprintf(stderr, "annot-import: link %s lacks a / b / dk, skipped\n", Lm.name[i]); json_free(j); continue; }
            /* (a / b may carry their own z as a third value: links across slices) */
            const double za = json_num(json_at(json_get(j, "a"), 2), z), zb = json_num(json_at(json_get(j, "b"), 2), z);
            if (!an_map(&F, um0, xa, ya, za, qa) || !an_map(&F, um0, xb, yb, zb, qb)) { nout++; json_free(j); continue; }
            const float rec[8] = {(float)qa[0], (float)qa[1], (float)qa[2], (float)qb[0], (float)qb[1], (float)qb[2], (float)dk->num, wn}; fwrite(rec, 4, 8, fp); npair++;
        } else fprintf(stderr, "annot-import: %s: unknown kind \"%s\", skipped\n", Lm.name[i], kind);
        json_free(j);
    }
    an_list_free(&Lm); fclose(fp); if (fi) fclose(fi);
    fprintf(fr, "]}\n"); fclose(fr);
    if (ref) fprintf(stderr, "annot-import: gate vs %s: %d of %d ray steps held out (|ref turns - 1| >= %g) -> %s/review.json\n", refp, nheld, ngated, gthr, out);
    else fprintf(stderr, "annot-import: --no-gate 1: every ray step imposed unchecked\n");
    if (defaulted_um) fprintf(stderr, "DEFAULTED: annot-import: %d marks without a voxel size in their volume name: 2.399 um (pass --um)\n", defaulted_um);
    if (nout) fprintf(stderr, "DEFAULTED: annot-import: %d mark points outside the FIELDS box dropped (their steps too)\n", nout);
    if (nnoz) fprintf(stderr, "DEFAULTED: annot-import: %d marks without a z (none of their own, no umbilicus for their slice) skipped\n", nnoz);
    if (ninward) fprintf(stderr, "annot-import: warning: %d ray points not farther from the origin than the previous one (rays should run outward)\n", ninward);
    /* the umbilicus points and their offsets from the FIELDS axis */
    snprintf(p, sizeof p, "%s/axisfix.txt", out); FILE *fa = fopen(p, "w"); snprintf(p, sizeof p, "%s/annot.json", out); FILE *fj = fopen(p, "w");
    if (!fa || !fj) { fprintf(stderr, "annot-import: cannot write into %s\n", out); return 1; }
    json_fprintf(fj, "{\"scroll\": \"%s\", \"fields\": \"%s\", \"rays\": %d, \"traces\": %d, \"links\": %d, \"pairs\": %d, \"pins\": %d, \"unsure\": %d, "
                     "\"held_for_review\": %d, \"dropped_outside\": %d, \"no_z\": %d, \"inward\": %d, \"other_scroll\": %d,\n \"umbilicus\": [", scroll, fields, nmark[0], nmark[1], nmark[2], npair, npin, nunsure, nheld, nout, nnoz, ninward, nother);
    int nfix = 0; const double umu = um_opt > 0 ? um_opt : um_seen > 0 ? um_seen : 2.399;   /* (umbilicus docs carry no volume: --um, else the marks') */
    if (nu && !(um_opt > 0) && !(um_seen > 0)) fprintf(stderr, "DEFAULTED: annot-import: no voxel size for the umbilicus docs (no --um, no mark volume): 2.399 um\n");
    for (int k = 0; k < nu; k++) {
        double q[3]; const double um0 = umu;
        if (!an_map(&F, um0, U[k].x, U[k].y, U[k].z, q)) { fprintf(stderr, "DEFAULTED: annot-import: umbilicus %s outside the FIELDS box, dropped\n", U[k].slice); continue; }
        double cy, cx; an_axis(&F, q[0], &cy, &cx); const double d = hypot(q[1] - cy, q[2] - cx);
        fprintf(fa, "%.3f %.3f %.3f\n", q[0], q[1], q[2]);
        json_fprintf(fj, "%s\n  {\"slice\": \"%s\", \"z\": %.2f, \"y\": %.2f, \"x\": %.2f, \"axis_y\": %.2f, \"axis_x\": %.2f, \"offset_vox\": %.2f, \"offset_mm\": %.3f}",
                     nfix ? "," : "", U[k].slice, q[0], q[1], q[2], cy, cx, d, d * F.um / 1000);
        fprintf(stderr, "annot-import: umbilicus %s: native z %.1f, %.1f voxels (%.3f mm) from the FIELDS axis\n", U[k].slice, q[0], d, d * F.um / 1000);
        nfix++;
    }
    fprintf(fj, "]}\n"); fclose(fa); fclose(fj);
    fprintf(stderr, "annot-import: %s: %d rays, %d traces, %d links -> %d pairs%s", scroll, nmark[0], nmark[1], nmark[2], npair, pins ? "" : "\n");
    if (pins) fprintf(stderr, ", %d pins (w offset %g, dir %d)\n", npin, woff, dir);
    fprintf(stderr, "annot-import: %d umbilicus points -> %s/axisfix.txt\n", nfix, out);
    free(U); free(F.cy); free(F.cx); if (ref) fit_free(ref);
    return 0;
}
