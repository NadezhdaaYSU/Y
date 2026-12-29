#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <errno.h>
#include <sys/mman.h>
#include "shadowplay_gui.h"

#ifndef MAP_32BIT
#define MAP_32BIT 0x40
#endif

#define POOL_SIZE (128 * 1024 * 1024) // 128 MB pool
static uint8_t* g_alloc_pool = NULL;
static size_t g_alloc_offset = 0;

static void init_allocator() {
    if (!g_alloc_pool) {
        g_alloc_pool = mmap(NULL, POOL_SIZE, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
        if (g_alloc_pool == MAP_FAILED) {
            perror("mmap MAP_32BIT failed");
            // Fallback to normal malloc
            g_alloc_pool = malloc(POOL_SIZE);
        }
        g_alloc_offset = 0;
    }
}

void* ymalloc(size_t size) {
    init_allocator();
    size = (size + 7) & ~7; // 8-byte alignment
    if (g_alloc_offset + size > POOL_SIZE) {
        fprintf(stderr, "Out of memory in 32-bit arena!\n");
        exit(1);
    }
    void* ptr = g_alloc_pool + g_alloc_offset;
    g_alloc_offset += size;
    return ptr;
}

void* yrealloc(void* ptr, size_t old_size, size_t new_size) {
    if (!ptr) return ymalloc(new_size);
    size_t aligned_old = (old_size + 7) & ~7;
    size_t aligned_new = (new_size + 7) & ~7;
    
    // In-place grow if it was the last allocated block
    if (g_alloc_pool + g_alloc_offset - aligned_old == (uint8_t*)ptr) {
        if (g_alloc_offset - aligned_old + aligned_new <= POOL_SIZE) {
            g_alloc_offset = g_alloc_offset - aligned_old + aligned_new;
            return ptr;
        }
    }
    
    void* new_ptr = ymalloc(new_size);
    memcpy(new_ptr, ptr, old_size);
    return new_ptr;
}

// ── String (YStr) ───────────────────────────────────────────

typedef struct {
    char* data;
    int32_t len;
    int32_t cap;
} YStr;

#define YSTR_HASH_SIZE 1048576
static void* g_ystr_hash[YSTR_HASH_SIZE];

static inline uint32_t ystr_hash_fn(void* p) {
    uintptr_t val = (uintptr_t)p;
    return (uint32_t)((val ^ (val >> 16)) & (YSTR_HASH_SIZE - 1));
}

static size_t g_ystr_count = 0;

// The table is never allowed to fill: a full one made this loop, and
// is_valid_ystr's, run forever (a program printing a string literal more
// than 1,048,576 times never returned). Strings are never freed, so a
// program making that many stops with a message instead.
static void register_ystr(void* p) {
    uint32_t h = ystr_hash_fn(p);
    while (g_ystr_hash[h] != NULL) {
        if (g_ystr_hash[h] == p) return;
        h = (h + 1) & (YSTR_HASH_SIZE - 1);
    }
    if (g_ystr_count >= YSTR_HASH_SIZE - YSTR_HASH_SIZE / 8) {
        printf("Y: out of memory: more than %d strings made (the runtime never frees one)\n",
               (int)(YSTR_HASH_SIZE - YSTR_HASH_SIZE / 8));
        exit(1);
    }
    g_ystr_count++;
    g_ystr_hash[h] = p;
}

static int is_valid_ystr(void* p) {
    if (!p) return 0;
    uint32_t h = ystr_hash_fn(p);
    while (g_ystr_hash[h] != NULL) {
        if (g_ystr_hash[h] == p) return 1;
        h = (h + 1) & (YSTR_HASH_SIZE - 1);
    }
    return 0;
}

static inline YStr* resolve_ystr(int32_t s) {
    if (s == 0) return NULL;
    if (is_valid_ystr((void*)(uintptr_t)s)) {
        return (YStr*)(uintptr_t)s;
    }
    int32_t actual_ptr = *(int32_t*)(uintptr_t)s;
    return (YStr*)(uintptr_t)actual_ptr;
}

// Return and integer-argument widths match the LLVM backend's declarations
// (`emit_prelude`) and the JIT's runtime (`src/cpu_jit/runtime.rs`). A handle
// or a length comes back as 64 bits: the backend declares `ptr`/`i64` and reads
// the whole register, and an `int32_t` return leaves its upper half unspecified.
// An index or a value the backend passes as `i64` is taken as `int64_t`, not
// truncated: `print_int(5000000000)` printed 705032704. Handle arguments stay
// `int32_t`: the pool is mapped MAP_32BIT, so a handle fits and loses nothing.
static int64_t ystr_of_bytes(const char* s, size_t n) {
    if (n >= INT32_MAX) {
        printf("Y: a string of %zu bytes is longer than the runtime holds\n", n);
        exit(1);
    }
    YStr* str = ymalloc(sizeof(YStr));
    str->len = (int32_t)n;
    str->cap = str->len + 1;
    str->data = ymalloc(str->cap);
    if (n) memcpy(str->data, s, n);
    str->data[n] = '\0';
    register_ystr(str);
    // printf("[runtime] ystr_new: registered=%p, len=%d, data='%s'\n", (void*)str, str->len, str->len < 100 ? str->data : "...long...");
    return (int64_t)(uintptr_t)str;
}

int64_t ystr_new(const char* s) {
    return ystr_of_bytes(s, s ? strlen(s) : 0);
}

int64_t ystr_clone(int32_t s) {
    YStr* src = resolve_ystr(s);
    if (!src) return ystr_new("");
    return ystr_of_bytes(src->data, src->len);
}

int32_t ystr_push(int32_t s, int32_t c) {
    YStr* str = resolve_ystr(s);
    if (!str) return 0;
    if (str->len + 1 >= str->cap) {
        int32_t old_cap = str->cap;
        str->cap = str->cap == 0 ? 8 : str->cap * 2;
        str->data = yrealloc(str->data, old_cap, str->cap);
    }
    str->data[str->len++] = (char)c;
    str->data[str->len] = '\0';
    return 0;
}

int32_t ystr_push_str(int32_t s, int32_t other) {
    YStr* str = resolve_ystr(s);
    YStr* oth = resolve_ystr(other);
    if (!str || !oth) return 0;
    int32_t new_len = str->len + oth->len;
    if (new_len >= str->cap) {
        int32_t old_cap = str->cap;
        str->cap = new_len + 1;
        str->data = yrealloc(str->data, old_cap, str->cap);
    }
    memcpy(str->data + str->len, oth->data, oth->len);
    str->len = new_len;
    str->data[str->len] = '\0';
    return 0;
}

int32_t ystr_eq(int32_t a, int32_t b) {
    YStr* strA = resolve_ystr(a);
    YStr* strB = resolve_ystr(b);
    if (!strA || !strB) return strA == strB;
    if (strA->len != strB->len) return 0;
    return memcmp(strA->data, strB->data, strA->len) == 0;
}

// `b` is a C text or, as every string literal of a Y program is, a `YStr`
// (the JIT's runtime has the same rule). Read as a C text, a `YStr` never
// equalled anything: `ystr_eq_cstr(s, "ab")` was false for every `s`.
int32_t ystr_eq_cstr(int32_t a, int32_t b) {
    if (is_valid_ystr((void*)(uintptr_t)b)) return ystr_eq(a, b);
    YStr* strA = resolve_ystr(a);
    const char* cstr = (const char*)(uintptr_t)b;
    if (!strA || !cstr) return 0;
    return strcmp(strA->data, cstr) == 0;
}

int64_t ystr_len(int32_t s) {
    YStr* str = resolve_ystr(s);
    if (!str) return 0;
    return str->len;
}

int32_t ystr_char_at(int32_t s, int64_t idx) {
    YStr* str = resolve_ystr(s);
    if (!str || idx < 0 || idx >= str->len) return 0;
    return str->data[idx];
}

int32_t ystr_free(int32_t s) {
    // Bump allocated, no-op
    return 0;
}

// ── Vector (YVec) ───────────────────────────────────────────

typedef struct {
    void* data;
    int32_t len;
    int32_t cap;
    int32_t elem_size;
} YVec;

int64_t yvec_new(int64_t elem_size) {
    YVec* v = ymalloc(sizeof(YVec));
    v->elem_size = (int32_t)elem_size;
    v->len = 0;
    v->cap = 8;
    v->data = ymalloc(v->cap * elem_size);
    // printf("[runtime] yvec_new: elem_size=%d -> v=0x%x, data=0x%x\n", elem_size, (int32_t)(uintptr_t)v, (int32_t)(uintptr_t)v->data);
    return (int64_t)(uintptr_t)v;
}

int32_t yvec_push(int32_t v, int32_t item) {
    YVec* vec = (YVec*)(uintptr_t)v;
    if (!vec) return 0;
    if (vec->len >= vec->cap) {
        int32_t old_cap = vec->cap;
        vec->cap *= 2;
        vec->data = yrealloc(vec->data, old_cap * vec->elem_size, vec->cap * vec->elem_size);
    }
    memcpy((char*)vec->data + vec->len * vec->elem_size, (void*)(uintptr_t)item, vec->elem_size);
    vec->len++;
    // if (vec->elem_size == 1 && vec->len < 10) {
    //     printf("[runtime] yvec_push_char: v=0x%x, len=%d, cap=%d, pushed='%c'\n", v, vec->len, vec->cap, ((char*)vec->data)[vec->len - 1]);
    // }
    return 0;
}

int64_t yvec_get(int32_t v, int64_t idx) {
    YVec* vec = (YVec*)(uintptr_t)v;
    if (!vec || idx < 0 || idx >= vec->len) return 0;
    return (int64_t)(uintptr_t)((char*)vec->data + idx * vec->elem_size);
}

int32_t yvec_get_char(int32_t v, int32_t idx) {
    YVec* vec = (YVec*)(uintptr_t)v;
    if (!vec) return 0;
    if (idx < 0 || idx >= vec->len) {
        // printf("[runtime] yvec_get_char OOB: v=0x%x, idx=%d, len=%d\n", v, idx, vec->len);
        return 0;
    }
    int32_t res = ((char*)vec->data)[idx];
    // printf("[runtime] yvec_get_char: v=0x%x, idx=%d, len=%d, val='%c'\n", v, idx, vec->len, res);
    return res;
}

int64_t yvec_len(int32_t v) {
    YVec* vec = (YVec*)(uintptr_t)v;
    if (!vec) return 0;
    // printf("[runtime] yvec_len: v=0x%x, len=%d\n", v, vec->len);
    return vec->len;
}

int32_t yvec_free(int32_t v) {
    // Bump allocated, no-op
    return 0;
}

// ── File I/O ─────────────────────────────────────────────

int64_t yfile_read_to_string(int32_t path) {
    YStr* p = resolve_ystr(path);
    if (!p) {
        // printf("[runtime] yfile_read_to_string: p is NULL!\n");
        return ystr_new("");
    }
    // printf("[runtime] yfile_read_to_string: path='%s'\n", p->data ? p->data : "NULL");
    FILE* f = fopen(p->data, "rb");
    if (!f) {
        // printf("[runtime] yfile_read_to_string: failed to open '%s'\n", p->data);
        return ystr_new("");
    }
    // Read to the end, not to a length asked for first: a directory's is
    // LONG_MAX and a pipe's -1 (both crashed here), a /proc file's is 0. The
    // string is every byte read, a 0 byte too.
    size_t cap = 1 << 16, n = 0, got;
    char* buf = malloc(cap);
    while (buf && (got = fread(buf + n, 1, cap - n, f)) > 0) {
        n += got;
        if (n == cap) {
            char* wider = cap < INT32_MAX ? realloc(buf, cap *= 2) : NULL;
            if (!wider) free(buf);
            buf = wider;
        }
    }
    fclose(f);
    if (!buf) {
        printf("Y: out of memory reading '%s'\n", p->data);
        exit(1);
    }
    int64_t res = ystr_of_bytes(buf, n);
    free(buf);
    return res;
}

int32_t yfile_write(int32_t path, int32_t contents) {
    YStr* p = resolve_ystr(path);
    YStr* c = resolve_ystr(contents);
    if (!p || !c) return 0;
    FILE* f = fopen(p->data, "wb");
    if (f) {
        fwrite(c->data, 1, c->len, f);
        fclose(f);
    }
    return 0;
}

// ── Utilities / Builtins ────────────────────────────────────

int32_t print_int(int64_t val) {
    printf("%lld", (long long)val);
    fflush(stdout);
    return 0;
}

int32_t print(int32_t s) {
    YStr* str = resolve_ystr(s);
    if (str && str->data) {
        fwrite(str->data, 1, str->len, stdout);
    }
    fflush(stdout);
    return 0;
}

int32_t println(int32_t s) {
    YStr* str = resolve_ystr(s);
    if (str && str->data) {
        fwrite(str->data, 1, str->len, stdout);
    }
    putchar('\n');
    fflush(stdout);
    return 0;
}

int32_t ychar_to_ascii(int32_t c) {
    return c;
}

// ── AST Enum Variant Constructors ───────────────────────────

static int32_t make_enum(int32_t tag, int32_t count, ...) {
    int32_t* P = NULL;
    if (count > 0) {
        P = ymalloc(count * sizeof(int32_t));
        va_list args;
        va_start(args, count);
        for (int32_t i = 0; i < count; i++) {
            P[i] = va_arg(args, int32_t);
        }
        va_end(args);
    }
    
    int32_t* U = ymalloc(1 * sizeof(int32_t));
    U[0] = (int32_t)(uintptr_t)P;
    
    int32_t* E = ymalloc(2 * sizeof(int32_t));
    E[0] = tag;
    E[1] = (int32_t)(uintptr_t)U;
    return (int32_t)(uintptr_t)E;
}

// TokenKind
int32_t TokenKind_MmaMod(int32_t f0) { return make_enum(40, 1, f0); }
int32_t TokenKind_HardwareTarget(int32_t f0) { return make_enum(71, 1, f0); }
int32_t TokenKind_AtUnknown(int32_t f0) { return make_enum(88, 1, f0); }
int32_t TokenKind_IntLit(int32_t f0) { return make_enum(127, 1, f0); }
int32_t TokenKind_FloatLit(int32_t f0) { return make_enum(128, 1, f0); }
int32_t TokenKind_StringLit(int32_t f0) { return make_enum(129, 1, f0); }
int32_t TokenKind_CharLit(int32_t f0) { return make_enum(130, 1, f0); }
int32_t TokenKind_Ident(int32_t f0) { return make_enum(131, 1, f0); }
int32_t TokenKind_Unknown(int32_t f0) { return make_enum(133, 1, f0); }

// Expr
int32_t Expr_Ident(int32_t f0) { return make_enum(4, 1, f0); }
int32_t Expr_IntLit(int32_t f0) { return make_enum(0, 1, f0); }
int32_t Expr_FloatLit(int32_t f0) { return make_enum(12, 1, f0); }
int32_t Expr_StringLit(int32_t f0) { return make_enum(3, 1, f0); }
int32_t Expr_CharLit(int32_t f0) { return make_enum(1, 1, f0); }
int32_t Expr_BoolLit(int32_t f0) { return make_enum(2, 1, f0); }
int32_t Expr_Call(int32_t f0, int32_t f1, int32_t f2) { return make_enum(6, 3, f0, f1, f2); }
int32_t Expr_Index(int32_t f0, int32_t f1) { return make_enum(8, 2, f0, f1); }
int32_t Expr_MemberAccess(int32_t f0, int32_t f1) { return make_enum(7, 2, f0, f1); }
int32_t Expr_Path(int32_t f0, int32_t f1) { return make_enum(9, 2, f0, f1); }
int32_t Expr_BinaryExpr(int32_t f0, int32_t f1, int32_t f2) { return make_enum(5, 3, f0, f1, f2); }
int32_t Expr_UnaryExpr(int32_t f0, int32_t f1) { return make_enum(10, 2, f0, f1); }
int32_t Expr_StructLit(int32_t f0, int32_t f1, int32_t f2) { return make_enum(11, 3, f0, f1, f2); }

// Stmt
int32_t Stmt_Let(int32_t f0, int32_t f1, int32_t f2) { return make_enum(0, 3, f0, f1, f2); }
int32_t Stmt_Return(int32_t f0) { return make_enum(1, 1, f0); }
int32_t Stmt_If(int32_t f0, int32_t f1, int32_t f2, int32_t f3, int32_t f4) { return make_enum(2, 5, f0, f1, f2, f3, f4); }
int32_t Stmt_While(int32_t f0, int32_t f1, int32_t f2, int32_t f3) { return make_enum(3, 4, f0, f1, f2, f3); }
int32_t Stmt_For(int32_t f0, int32_t f1, int32_t f2, int32_t f3, int32_t f4, int32_t f5, int32_t f6) { return make_enum(4, 7, f0, f1, f2, f3, f4, f5, f6); }
int32_t Stmt_Match(int32_t f0, int32_t f1, int32_t f2) { return make_enum(5, 3, f0, f1, f2); }
int32_t Stmt_Assign(int32_t f0, int32_t f1) { return make_enum(6, 2, f0, f1); }
int32_t Stmt_CompoundAssign(int32_t f0, int32_t f1, int32_t f2) { return make_enum(7, 3, f0, f1, f2); }
int32_t Stmt_ExprStmt(int32_t f0) { return make_enum(8, 1, f0); }
int32_t Stmt_SafeBlock(int32_t f0, int32_t f1) { return make_enum(9, 2, f0, f1); }

// MatchPattern
int32_t MatchPattern_Ident(int32_t f0) { return make_enum(0, 1, f0); }
int32_t MatchPattern_EnumVariant(int32_t f0, int32_t f1) { return make_enum(1, 2, f0, f1); }
int32_t MatchPattern_Literal(int32_t f0) { return make_enum(2, 1, f0); }

int64_t String_new(const char* s) {
    // A Y string literal reaches here as a string HANDLE - the LLVM backend
    // turns every literal into a YStr - not as text. Read as text, the
    // handle's own bytes came out: `String_new("hi")` printed `(`. A handle
    // is copied; text is what the name says.
    if (is_valid_ystr((void*)s)) return ystr_clone((int32_t)(uintptr_t)s);
    return ystr_new(s);
}

int64_t str_to_i64(int32_t s) {
    YStr* str = resolve_ystr(s);
    if (!str || !str->data) return 0;
    return strtoll(str->data, NULL, 10);
}

// A program's command-line arguments and whole files, for the LLVM backend's
// `args_len()`, `arg(i)` and `read_file(&path)` (its IO_HELPERS make the bytes
// a typed `Vec<U8>`: a malloc'd buffer, its length and its capacity). Any
// failure stops the program with the line and the reason, exit code 1.
static int ysu_saved_argc = 0;
static char** ysu_saved_argv = NULL;

int64_t ysu_args_len(void) {
    return ysu_saved_argc > 1 ? (int64_t)ysu_saved_argc - 1 : 0;
}

static void* ysu_copy_bytes(const char* src, size_t n, int64_t* out_len, int64_t* out_cap) {
    char* d = malloc(n ? n : 1);
    if (!d) { printf("Y: out of memory\n"); exit(1); }
    if (n) memcpy(d, src, n);
    *out_len = (int64_t)n;
    *out_cap = (int64_t)n;
    return d;
}

// Argument i, 0 the first after the program's name.
void* ysu_arg_bytes(int64_t i, int32_t line, int64_t* out_len, int64_t* out_cap) {
    int64_t n = ysu_args_len();
    if (i < 0 || i >= n) {
        printf("Y: line %d: argument %lld asked for, and the program has %lld\n", line, (long long)i, (long long)n);
        exit(1);
    }
    const char* a = ysu_saved_argv[i + 1];
    return ysu_copy_bytes(a, strlen(a), out_len, out_cap);
}

// The whole file named by the `len` bytes at `path`.
void* ysu_read_file(const char* path, int64_t len, int32_t line, int64_t* out_len, int64_t* out_cap) {
    if (len <= 0 || memchr(path, 0, (size_t)len)) {
        printf("Y: line %d: read_file: the name is empty or holds a 0 byte\n", line);
        exit(1);
    }
    char* name = malloc((size_t)len + 1);
    if (!name) { printf("Y: out of memory\n"); exit(1); }
    memcpy(name, path, (size_t)len);
    name[len] = 0;
    FILE* f = fopen(name, "rb");
    if (!f) {
        printf("Y: line %d: cannot read the file '%s': %s\n", line, name, strerror(errno));
        exit(1);
    }
    size_t cap = 1 << 16, n = 0;
    char* d = malloc(cap);
    if (!d) { printf("Y: out of memory reading '%s'\n", name); exit(1); }
    for (;;) {
        if (n == cap) {
            if (cap > SIZE_MAX / 2) { printf("Y: out of memory reading '%s'\n", name); exit(1); }
            char* g = realloc(d, cap * 2);
            if (!g) { printf("Y: out of memory reading '%s'\n", name); exit(1); }
            d = g;
            cap *= 2;
        }
        size_t got = fread(d + n, 1, cap - n, f);
        n += got;
        if (got == 0) break;
    }
    if (ferror(f)) {
        printf("Y: line %d: an error reading the file '%s'\n", line, name);
        exit(1);
    }
    fclose(f);
    free(name);
    *out_len = (int64_t)n;
    *out_cap = (int64_t)cap;
    return d;
}

// Writes (append 0) or appends (1) the n bytes at `data` to the file named by
// the `len` bytes at `path`.
void ysu_write_file(const char* path, int64_t len, const char* data, int64_t n, int32_t append, int32_t line) {
    if (len <= 0 || memchr(path, 0, (size_t)len)) {
        printf("Y: line %d: %s: the name is empty or holds a 0 byte\n", line, append ? "append_file" : "write_file");
        exit(1);
    }
    char* name = malloc((size_t)len + 1);
    if (!name) { printf("Y: out of memory\n"); exit(1); }
    memcpy(name, path, (size_t)len);
    name[len] = 0;
    FILE* f = fopen(name, append ? "ab" : "wb");
    if (!f) {
        printf("Y: line %d: cannot write the file '%s': %s\n", line, name, strerror(errno));
        exit(1);
    }
    if (n > 0 && fwrite(data, 1, (size_t)n, f) != (size_t)n) {
        printf("Y: line %d: cannot write the file '%s': %s\n", line, name, strerror(errno));
        exit(1);
    }
    if (fclose(f) != 0) {
        printf("Y: line %d: cannot write the file '%s': %s\n", line, name, strerror(errno));
        exit(1);
    }
    free(name);
}

// Entry Point
int32_t ysu_main(void);
#ifndef Y_NO_MAIN
int main(int argc, char** argv) {
    ysu_saved_argc = argc;
    ysu_saved_argv = argv;
    init_allocator();
    size_t stack_size = 4 * 1024 * 1024; // 4 MB stack
    void* stack_alloc = ymalloc(stack_size);
    void* stack_top = (char*)stack_alloc + stack_size;
    
    // Align stack pointer to 16-byte boundary for ABI compliance
    uintptr_t stack_top_aligned = ((uintptr_t)stack_top) & ~0xfULL;

    // printf("[runtime] 32-bit stack allocated at %p, top aligned at %p\n", stack_alloc, (void*)stack_top_aligned);
    // fflush(stdout);

    register uintptr_t rsp_val __asm__("rbx") = stack_top_aligned;
    __asm__ volatile(
        "movq %0, %%rsp\n\t"
        "call ysu_main\n\t"
        "movl %%eax, %%edi\n\t"
        "call exit\n\t"
        :
        : "r"(rsp_val)
        : "rdi", "memory"
    );
    return 0;
}
#endif
