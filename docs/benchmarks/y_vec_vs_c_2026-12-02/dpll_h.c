/* DPLL with two watched literals over flat arrays, on random 3-SAT
 * instances near the threshold (ratio 4.26). The same algorithm as dpll.ysu,
 * step for step: the decision and conflict counts must agree. A literal is
 * 2*v + s (s = 1: negated). Each clause watches its literals at positions 0
 * and 1; position 2 is the spare. Watch lists are linked lists of slots
 * (2*c + w) through head[lit] and nxt[slot]. A model is checked against
 * every clause before SAT is reported. */
#include <stdio.h>
#include <stdlib.h>

static long x;
static long rnd(long n) { x = (x * 1103515245 + 12345) % 2147483648L; return (x / 65536) % n; }

typedef struct { int *data; long len, cap; } vec;
static vec *cl_, *head_, *nxt_, *val_, *trail_, *dl_, *dlit_, *flipped_;
#define cl (cl_->data)
#define head (head_->data)
#define nxt (nxt_->data)
#define val (val_->data)
#define trail (trail_->data)
#define dl (dl_->data)
#define dlit (dlit_->data)
#define flipped (flipped_->data)
static vec *mk(long n) { vec *v = malloc(sizeof(vec)); v->data = malloc(n * sizeof(int)); v->len = n; v->cap = n; return v; }
static long tn, qhead;

static int litval(int l) { int a = val[l >> 1]; if (a == 0) return 0; return ((a == 1) ^ (l & 1)) ? 1 : 2; }
static void assign(int l) { val[l >> 1] = (l & 1) ? 2 : 1; trail[tn++] = l; }

static int propagate(void) {
    while (qhead < tn) {
        int fl = trail[qhead++] ^ 1;
        int prev = -1, s = head[fl];
        while (s != -1) {
            int nx = nxt[s], c = s >> 1, w = s & 1;
            int other = cl[3 * c + (1 - w)];
            if (litval(other) == 1) { prev = s; s = nx; continue; }
            int sp = cl[3 * c + 2];
            if (litval(sp) != 2) {
                cl[3 * c + 2] = cl[3 * c + w];
                cl[3 * c + w] = sp;
                if (prev == -1) head[fl] = nx; else nxt[prev] = nx;
                nxt[s] = head[sp];
                head[sp] = s;
                s = nx;
                continue;
            }
            if (litval(other) == 2) { qhead = tn; return 0; }
            assign(other);
            prev = s;
            s = nx;
        }
    }
    return 1;
}

static void undo(long k) { while (tn > k) { tn--; val[trail[tn] >> 1] = 0; } qhead = k; }

int main(void) {
    long n = 110, m = 469, seeds = 40;
    long total_dec = 0, total_conf = 0, sat = 0, check = 0;
    cl_ = mk(3 * m); head_ = mk(2 * n); nxt_ = mk(2 * m); val_ = mk(n); trail_ = mk(n); dl_ = mk(n); dlit_ = mk(n); flipped_ = mk(n);
    for (long seed = 1; seed <= seeds; seed++) {
        x = seed * 7919;
        for (long c = 0; c < m; c++) {
            for (long k = 0; k < 3; k++) {
                long v = rnd(n);
                cl[3 * c + k] = (int)(2 * v + rnd(2));
            }
        }
        for (long l = 0; l < 2 * n; l++) head[l] = -1;
        for (long v = 0; v < n; v++) val[v] = 0;
        for (long c = 0; c < m; c++) {
            for (long w = 0; w < 2; w++) {
                int l = cl[3 * c + w];
                nxt[2 * c + w] = head[l];
                head[l] = (int)(2 * c + w);
            }
        }
        tn = 0; qhead = 0;
        long nd = 0, dec = 0, conf = 0, hint = 0, result = 0;
        for (;;) {
            if (!propagate()) {
                conf++;
                while (nd > 0 && flipped[nd - 1]) { undo(dl[nd - 1]); nd--; }
                if (nd == 0) { result = 2; break; }
                undo(dl[nd - 1]);
                dlit[nd - 1] ^= 1;
                flipped[nd - 1] = 1;
                assign(dlit[nd - 1]);
                hint = 0;
                continue;
            }
            while (hint < n && val[hint] != 0) hint++;
            if (hint == n) { result = 1; break; }
            dl[nd] = (int)tn; dlit[nd] = (int)(2 * hint); flipped[nd] = 0; nd++;
            assign((int)(2 * hint));
            dec++;
        }
        if (result == 1) {
            for (long c = 0; c < m; c++) {
                int ok = 0;
                for (long k = 0; k < 3; k++) if (litval(cl[3 * c + k]) == 1) ok = 1;
                if (!ok) { printf("BAD MODEL seed %ld\n", seed); return 1; }
            }
            sat++;
            for (long v = 0; v < n; v++) check = (check * 31 + val[v]) % 1000000007;
        }
        total_dec += dec; total_conf += conf;
    }
    printf("%ld sat of %ld, decisions %ld, conflicts %ld, check %ld\n", sat, seeds, total_dec, total_conf, check);
    return 0;
}
