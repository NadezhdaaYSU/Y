//! A launcher that runs one kernel of a PTX file as one thread (or as one
//! block of as many threads as a third argument says), in a process of its
//! own. A Y stop on the GPU ends with `trap`, and a trap poisons the CUDA
//! context of the process that launched it, so each GPU run must be a child
//! process and not a launch inside the test.
//!
//! The launcher prints nothing of its own on standard output, so that holds
//! only what the kernel printed. Its exit status: 0 when the launch ended,
//! 3 on CUDA_ERROR_ASSERT (710, the status a Y stop gives), 4 on any other
//! error, 5 when there is no GPU, 2 on a bad command line or file.

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

pub const LAUNCHER_C: &str = r#"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
typedef int R;
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 2;
    unsigned threads = argc == 4 ? strtoul(argv[3], 0, 10) : 1;
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) return 5;
    R (*init)(unsigned) = (R (*)(unsigned))dlsym(h, "cuInit");
    R (*dev)(int *, int) = (R (*)(int *, int))dlsym(h, "cuDeviceGet");
    R (*ctx)(void **, unsigned, int) = (R (*)(void **, unsigned, int))dlsym(h, "cuCtxCreate_v2");
    R (*load)(void **, const void *) = (R (*)(void **, const void *))dlsym(h, "cuModuleLoadData");
    R (*getf)(void **, void *, const char *) = (R (*)(void **, void *, const char *))dlsym(h, "cuModuleGetFunction");
    R (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) =
        (R (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **))dlsym(h, "cuLaunchKernel");
    R (*sync)(void) = (R (*)(void))dlsym(h, "cuCtxSynchronize");
    if (!init || !dev || !ctx || !load || !getf || !launch || !sync) return 5;
    int d; void *c, *m, *f;
    if (init(0) || dev(&d, 0)) return 5;
    if (ctx(&c, 0, d)) return 5;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 2;
    fseek(in, 0, SEEK_END); long n = ftell(in); fseek(in, 0, SEEK_SET);
    char *text = calloc(n + 1, 1);
    if (fread(text, 1, n, in) != (size_t)n) return 2;
    R r = load(&m, text);
    if (r) { fprintf(stderr, "load %d\n", r); return 4; }
    if ((r = getf(&f, m, argv[2]))) { fprintf(stderr, "function %d\n", r); return 4; }
    if ((r = launch(f, 1, 1, 1, threads, 1, 1, 0, 0, 0, 0))) { fprintf(stderr, "launch %d\n", r); return 4; }
    r = sync();
    fflush(stdout);
    if (r == 710) { fprintf(stderr, "CUDA_ERROR_ASSERT\n"); return 3; }
    if (r) { fprintf(stderr, "sync %d\n", r); return 4; }
    return 0;
}
"#;

/// Builds the launcher once per test process with clang; `None` when it
/// cannot be built or this machine has no GPU (a module holding one empty
/// kernel does not load and run).
pub fn launcher() -> Option<PathBuf> {
    static L: Mutex<Option<Option<PathBuf>>> = Mutex::new(None);
    let mut l = L.lock().unwrap();
    if let Some(v) = &*l {
        return v.clone();
    }
    let dir = std::env::temp_dir().join(format!("y_one_thread_launch_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("launcher folder");
    std::fs::write(dir.join("launch.c"), LAUNCHER_C).unwrap();
    let bin = dir.join("launch");
    let built = Command::new("clang").args(["-O1", "-o"]).arg(&bin).arg(dir.join("launch.c")).arg("-ldl").output();
    let ok = built.is_ok_and(|o| o.status.success());
    let probe = dir.join("probe.ptx");
    std::fs::write(&probe, ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry k()\n{\n\tret;\n}\n").unwrap();
    let gpu = ok && Command::new(&bin).arg(&probe).arg("k").output().is_ok_and(|o| o.status.code() == Some(0));
    *l = Some(if gpu { Some(bin) } else { None });
    l.clone().unwrap()
}
