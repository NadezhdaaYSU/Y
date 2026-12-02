/* dpll.ysu's semantics written in C: every array a vector (heap header
 * { data, len, cap }), every index checked against len (a noreturn cold stop),
 * push with a capacity check, the trail and decision stack as vectors with
 * push and pop, functions static. */
#include <stdio.h>
#include <stdlib.h>
typedef struct { int *data; long len, cap; } vec;
typedef struct { long *data; long len, cap; } vecl;
__attribute__((noreturn, cold, noinline)) static void oob(long i, long n) { printf("oob %ld %ld\n", i, n); exit(1); }
__attribute__((noinline, cold)) static void grow(vec *v) { long c = v->cap * 2 > 8 ? v->cap * 2 : 8; v->data = realloc(v->data, c * sizeof(int)); v->cap = c; }
__attribute__((noinline, cold)) static void growl(vecl *v) { long c = v->cap * 2 > 8 ? v->cap * 2 : 8; v->data = realloc(v->data, c * sizeof(long)); v->cap = c; }
#ifdef NO_CHECKS
static inline int *at(vec *v, long i) { return &v->data[i]; }
static inline long *atl(vecl *v, long i) { return &v->data[i]; }
#else
static inline int *at(vec *v, long i) { if ((unsigned long)i >= (unsigned long)v->len) oob(i, v->len); return &v->data[i]; }
static inline long *atl(vecl *v, long i) { if ((unsigned long)i >= (unsigned long)v->len) oob(i, v->len); return &v->data[i]; }
#endif
static inline void push(vec *v, int x) { if (v->len == v->cap) grow(v); v->data[v->len++] = x; }
static inline void pushl(vecl *v, long x) { if (v->len == v->cap) growl(v); v->data[v->len++] = x; }
static inline int pop(vec *v) { if (v->len == 0) oob(0, 0); return v->data[--v->len]; }
static vec *mk(void) { vec *v = calloc(1, sizeof(vec)); return v; }

static long x;
static long rnd(long n) { x = (x * 1103515245 + 12345) % 2147483648L; return (x / 65536) % n; }

static int litval(vec *val, int l) { int a = *at(val, l >> 1); if (a == 0) return 0; if ((l & 1) == 0) return a == 1 ? 1 : 2; return a == 2 ? 1 : 2; }
static void assign(vec *val, vec *trail, int l) { *at(val, l >> 1) = (l & 1) ? 2 : 1; push(trail, l); }

static int propagate(vec *cl, vec *head, vec *nxt, vec *val, vec *trail, vecl *st) {
    long q = *atl(st, 0);
    while (q < trail->len) {
        int fl = *at(trail, q) ^ 1;
        q++;
        int prev = -1, s = *at(head, fl);
        while (s != -1) {
            int nx = *at(nxt, s), c = s >> 1, w = s & 1;
            int other = *at(cl, 3 * c + (1 - w));
            int ov = litval(val, other);
            if (ov == 1) { prev = s; s = nx; continue; }
            int sp = *at(cl, 3 * c + 2);
            if (litval(val, sp) != 2) {
                *at(cl, 3 * c + 2) = *at(cl, 3 * c + w);
                *at(cl, 3 * c + w) = sp;
                if (prev == -1) *at(head, fl) = nx; else *at(nxt, prev) = nx;
                *at(nxt, s) = *at(head, sp);
                *at(head, sp) = s;
                s = nx;
                continue;
            }
            if (ov == 2) { *atl(st, 0) = trail->len; return 0; }
            assign(val, trail, other);
            prev = s;
            s = nx;
        }
    }
    *atl(st, 0) = q;
    return 1;
}

static void undo(vec *val, vec *trail, vecl *st, long k) { while (trail->len > k) { int l = pop(trail); *at(val, l >> 1) = 0; } *atl(st, 0) = k; }

int main(void) {
    long n = 110, m = 469, seeds = 40;
    vec *cl = mk(), *head = mk(), *nxt = mk(), *val = mk(), *trail = mk(), *dlit = mk(), *flipped = mk();
    vecl *dl = calloc(1, sizeof(vecl)), *st = calloc(1, sizeof(vecl));
    pushl(st, 0);
    long total_dec = 0, total_conf = 0, sat = 0, check = 0;
    for (long seed = 1; seed <= seeds; seed++) {
        x = seed * 7919;
        cl->len = 0;
        for (long i = 0; i < 3 * m; i++) { long v = rnd(n); push(cl, (int)(2 * v + rnd(2))); }
        head->len = 0; for (long i = 0; i < 2 * n; i++) push(head, -1);
        val->len = 0; for (long i = 0; i < n; i++) push(val, 0);
        nxt->len = 0; for (long i = 0; i < 2 * m; i++) push(nxt, 0);
        for (long c = 0; c < m; c++) {
            int l0 = *at(cl, 3 * c); *at(nxt, 2 * c) = *at(head, l0); *at(head, l0) = (int)(2 * c);
            int l1 = *at(cl, 3 * c + 1); *at(nxt, 2 * c + 1) = *at(head, l1); *at(head, l1) = (int)(2 * c + 1);
        }
        trail->len = 0; dl->len = 0; dlit->len = 0; flipped->len = 0; *atl(st, 0) = 0;
        long dec = 0, conf = 0, hint = 0, result = 0;
        while (result == 0) {
            if (propagate(cl, head, nxt, val, trail, st) == 0) {
                conf++;
                long nd = dl->len;
                while (nd > 0 && *at(flipped, nd - 1) == 1) { undo(val, trail, st, *atl(dl, nd - 1)); dl->len--; pop(dlit); pop(flipped); nd--; }
                if (nd == 0) result = 2;
                else { undo(val, trail, st, *atl(dl, nd - 1)); *at(dlit, nd - 1) ^= 1; *at(flipped, nd - 1) = 1; assign(val, trail, *at(dlit, nd - 1)); hint = 0; }
            } else {
                while (hint < n && *at(val, hint) != 0) hint++;
                if (hint == n) result = 1;
                else { pushl(dl, trail->len); push(dlit, (int)(2 * hint)); push(flipped, 0); assign(val, trail, (int)(2 * hint)); dec++; }
            }
        }
        if (result == 1) {
            for (long c = 0; c < m; c++) {
                int ok = 0;
                for (long k = 0; k < 3; k++) if (litval(val, *at(cl, 3 * c + k)) == 1) ok = 1;
                if (!ok) { printf("BAD MODEL\n"); return 1; }
            }
            sat++;
            for (long v = 0; v < n; v++) check = (check * 31 + *at(val, v)) % 1000000007;
        }
        total_dec += dec; total_conf += conf;
    }
    printf("%ld sat, decisions %ld, conflicts %ld, check %ld\n", sat, total_dec, total_conf, check);
    return 0;
}
