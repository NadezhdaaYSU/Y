// ============================================================
//  Y  —  C-ABI Shared Library Export Interface
//  c_api.rs
//
//  Provides C-compatible export functions for Python (ctypes/PyTorch),
//  C/C++ runtimes, and external JIT execution agents.
// ============================================================

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;

use crate::autotuner::{Autotuner, Precision};
use crate::lexer::Lexer;
use crate::parser::Parser;
use crate::ptx_emitter::PtxEmitter;
use crate::type_checker::TypeChecker;

/// Compiles a Y language source code string into NVIDIA PTX assembly.
///
/// # Safety
/// `source_ptr` and `target_sm` must be valid, null-terminated C strings.
/// The returned pointer must be freed using `y_free_string`.
#[no_mangle]
pub unsafe extern "C" fn y_compile_to_ptx(
    source_ptr: *const c_char,
    target_sm: *const c_char,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    compile_to_ptx(source_ptr, target_sm, None, error_out)
}

/// `y_compile_to_ptx` with debug information, as the CLI's `--emit-ptx
/// --lineinfo` (`level` 1: a line table, which compute-sanitizer and
/// profilers attribute to Y lines) or `--emit-ptx -g` (`level` 2: the line
/// table and each kernel's variables, which cuda-gdb shows). The PTX's
/// instructions are the same at every level.
///
/// `source_path` names the file the debug information points at; the caller
/// writes the source there, since the text alone has no file a debugger
/// could show. `level` 0 is `y_compile_to_ptx`; any other level, or a missing
/// path, is refused.
///
/// # Safety
/// As `y_compile_to_ptx`; `source_path` must be a valid, null-terminated C
/// string, or null with `level` 0.
#[no_mangle]
pub unsafe extern "C" fn y_compile_to_ptx_debug(
    source_ptr: *const c_char,
    target_sm: *const c_char,
    source_path: *const c_char,
    level: u32,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    let refuse = |msg: &str| {
        if !error_out.is_null() {
            *error_out = CString::new(msg).unwrap().into_raw();
        }
        ptr::null_mut()
    };
    if level == 0 {
        return compile_to_ptx(source_ptr, target_sm, None, error_out);
    }
    if level > 2 {
        return refuse("debug level must be 0 (none), 1 (line table) or 2 (line table and variables)");
    }
    if source_path.is_null() {
        return refuse("debug information needs the path of the source file it describes");
    }
    let Ok(path) = CStr::from_ptr(source_path).to_str() else {
        return refuse("Invalid UTF-8 source path");
    };
    if path.is_empty() {
        return refuse("debug information needs the path of the source file it describes");
    }
    compile_to_ptx(source_ptr, target_sm, Some((std::path::Path::new(path), level == 2)), error_out)
}

/// The two entry points' compile: `debug` is the source's path and whether
/// to describe the variables too (`-g`) or only the lines (`--lineinfo`).
unsafe fn compile_to_ptx(
    source_ptr: *const c_char,
    target_sm: *const c_char,
    debug: Option<(&std::path::Path, bool)>,
    error_out: *mut *mut c_char,
) -> *mut c_char {
    if source_ptr.is_null() {
        if !error_out.is_null() {
            *error_out = CString::new("Source pointer is null").unwrap().into_raw();
        }
        return ptr::null_mut();
    }

    let source = match CStr::from_ptr(source_ptr).to_str() {
        Ok(s) => s,
        Err(_) => {
            if !error_out.is_null() {
                *error_out = CString::new("Invalid UTF-8 source string").unwrap().into_raw();
            }
            return ptr::null_mut();
        }
    };

    let sm_str = if target_sm.is_null() {
        ""
    } else {
        CStr::from_ptr(target_sm).to_str().unwrap_or("")
    };

    // Step 1: Lexical Analysis
    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize();

    // Step 2: Parsing
    let mut parser = Parser::new(tokens);
    let mut ast = match parser.parse_program() {
        Ok(a) => a,
        Err(e) => {
            if !error_out.is_null() {
                *error_out = CString::new(format!("Parser Error: {}", e)).unwrap().into_raw();
            }
            return ptr::null_mut();
        }
    };
    // Generic functions: one copy per list of types (`crate::generics`).
    if let Err(e) = crate::generics::monomorphize(&mut ast) {
        if !error_out.is_null() {
            *error_out = CString::new(format!("Generics Error: {}", e.join("; "))).unwrap().into_raw();
        }
        return ptr::null_mut();
    }

    // Step 3: Type Checking
    let mut type_checker = TypeChecker::new();
    type_checker.check_program(&ast);
    if !type_checker.errors.is_empty() {
        if !error_out.is_null() {
            *error_out = CString::new(format!("TypeChecker Error: {}", type_checker.errors.join("; "))).unwrap().into_raw();
        }
        return ptr::null_mut();
    }

    // Step 4: Hardware-Sentient Probe & Target Selection. A library call does
    // not print the profile on the caller's stdout (`sentinel::set_quiet`).
    crate::sentinel::set_quiet(true);
    let mut hw_profile = crate::sentinel::check_or_probe_hardware();
    if !sm_str.is_empty() && sm_str != "auto" {
        // The caller NAMED a target. One that names no architecture is the
        // caller's error, and is refused rather than quietly replaced by the
        // floor - the floor is for "nothing is known", not for "something
        // invalid was asked for".
        if crate::ptx_emitter::ptx_target_for(sm_str).assumed.is_some() {
            if !error_out.is_null() {
                *error_out = CString::new(format!(
                    "target_sm `{}` does not name a GPU architecture; pass e.g. \
                     \"sm_80\" or \"sm_89\", or \"auto\" to use this machine's profile",
                    sm_str
                ))
                .unwrap()
                .into_raw();
            }
            return ptr::null_mut();
        }
        hw_profile.sm_version = sm_str.to_string();
    }
    // No "empty means sm_80" here any more. It turned "no architecture is
    // known" into a probed-looking sm_80, which `@require(sm >= 80)` would
    // then read as a fact; and it did not cover a GPU-less machine's `0.0`,
    // which went to `PtxEmitter` as `.target sm_00`. `ptx_target_for` decides
    // both, once, and marks the floor as ASSUMED.

    // `@require` is evaluated against the target actually being compiled for.
    // This entry point bypasses the CLI's dispatch, which is the only place it
    // used to be checked - so a kernel declaring `@require(sm >= 89)` compiled
    // to sm_80 PTX here and returned with no error.
    let (_, require_errors) = crate::require::check_program(&ast, &hw_profile);
    if !require_errors.is_empty() {
        if !error_out.is_null() {
            *error_out = CString::new(require_errors.join("\n")).unwrap().into_raw();
        }
        return ptr::null_mut();
    }

    let mut emitter = PtxEmitter::new_with_profile(&hw_profile);
    if let Some((path, variables)) = debug {
        // This entry point resolves no `import`: every item is the text's own,
        // so every line is a line of `path` (`.file 1`).
        emitter.enable_line_info(path, &[]);
        if variables {
            emitter.enable_debug_info();
        }
    }
    let ptx_output = emitter.emit_program(&ast, &hw_profile);

    // The emitter's refusals were discarded here, so a program it could not
    // lower came back to the C caller as a PTX string and a null error.
    //
    // `y_interpret_kernel` below has this exact fix, with this exact comment,
    // and the PTX path never got it - the "a correct guard is worthless where
    // it is not called" shape, for the third time in this repo. Everything
    // `PtxEmitter` refuses went out this door silently: `tma_load` and
    // `wgmma_async` (which assemble to nothing), the intrinsic arity gate, the
    // unknown-call gate, and now a source with no `kernel` in it, which
    // returned a three-line `.version`/`.target` header as though it were a
    // compiled program.
    if !emitter.emit_errors.is_empty() {
        if !error_out.is_null() {
            *error_out = CString::new(emitter.emit_errors.join("\n"))
                .unwrap()
                .into_raw();
        }
        return ptr::null_mut();
    }

    if !error_out.is_null() {
        *error_out = ptr::null_mut();
    }

    CString::new(ptx_output).unwrap().into_raw()
}

/// Generates candidate tile configurations in JSON format for dynamic autotuning.
///
/// `is_fp8` must reflect the actual precision of the kernel being tuned for -
/// it directly drives shared-memory/occupancy math (FP8 loads half the bytes
/// per element of F16) and cannot be inferred from the tile shapes alone.
///
/// # Safety
/// The returned pointer must be freed using `y_free_string`.
#[no_mangle]
pub unsafe extern "C" fn y_autotune_search_space_json(m: u32, n: u32, k: u32, is_fp8: bool) -> *mut c_char {
    let precision = if is_fp8 { Precision::Fp8 } else { Precision::F16 };
    let candidates = Autotuner::generate_candidates(m, n, k, precision);

    let json_items: Vec<String> = candidates
        .iter()
        .map(|c| {
            format!(
                "{{\"cta_m\":{},\"cta_n\":{},\"cta_k\":{},\"warps_m\":{},\"warps_n\":{},\"num_stages\":{},\"num_warps\":{},\"is_fp8\":{}}}",
                c.cta_m, c.cta_n, c.cta_k, c.warps_m, c.warps_n, c.num_stages, c.num_warps, is_fp8
            )
        })
        .collect();

    let json_output = format!("[{}]", json_items.join(","));
    CString::new(json_output).unwrap().into_raw()
}

/// Checks that a Y program parses, type-checks and lowers through the CPU
/// emitter; returns 0 if it does. That emitter refuses `kernel` items, so a
/// program with a kernel is refused here too. It executes nothing, whatever its name says:
/// the CPU interpreter that runs kernels is `python/y_lang/interpreter.py`,
/// which interprets the PTX `y_compile_to_ptx` returns.
///
/// # Safety
/// `source_ptr` must be a valid, null-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn y_interpret_kernel(source_ptr: *const c_char, error_out: *mut *mut c_char) -> i32 {
    if source_ptr.is_null() {
        if !error_out.is_null() {
            *error_out = CString::new("Source pointer is null").unwrap().into_raw();
        }
        return -1;
    }

    let source = match CStr::from_ptr(source_ptr).to_str() {
        Ok(s) => s,
        Err(_) => {
            if !error_out.is_null() {
                *error_out = CString::new("Invalid UTF-8 source string").unwrap().into_raw();
            }
            return -1;
        }
    };

    let mut lexer = Lexer::new(source);
    let tokens = lexer.tokenize();
    let mut parser = Parser::new(tokens);
    let mut ast = match parser.parse_program() {
        Ok(a) => a,
        Err(e) => {
            if !error_out.is_null() {
                *error_out = CString::new(format!("Parser Error: {}", e)).unwrap().into_raw();
            }
            return -1;
        }
    };
    // Generic functions: one copy per list of types (`crate::generics`).
    if let Err(e) = crate::generics::monomorphize(&mut ast) {
        if !error_out.is_null() {
            *error_out = CString::new(format!("Generics Error: {}", e.join("; "))).unwrap().into_raw();
        }
        return -1;
    }

    let mut type_checker = TypeChecker::new();
    type_checker.check_program(&ast);

    let mut errors = type_checker.errors;
    errors.extend(type_checker.linear_tracker.errors);
    if !errors.is_empty() {
        if !error_out.is_null() {
            *error_out = CString::new(format!("TypeChecker Error: {}", errors.join("; ")))
                .unwrap().into_raw();
        }
        return -1;
    }

    let mut cpu_emitter = crate::cpu_emitter::CpuEmitter::new();
    let _code = cpu_emitter.emit_program(&ast);

    // The emitter's refusals were discarded here, so a program it could not
    // lower returned 0 (success) to the C caller.
    if !cpu_emitter.emit_errors.is_empty() {
        if !error_out.is_null() {
            *error_out = CString::new(cpu_emitter.emit_errors.join("\n"))
                .unwrap()
                .into_raw();
        }
        return -1;
    }

    if !error_out.is_null() {
        *error_out = ptr::null_mut();
    }
    0
}

/// Selects optimal autotuner configuration in JSON format.
///
/// `is_fp8` must reflect the actual precision of the kernel being tuned for -
/// see `y_autotune_search_space_json`.
///
/// # Safety
/// The returned pointer must be freed using `y_free_string`.
#[no_mangle]
pub unsafe extern "C" fn y_autotune_select_config_json(m: u32, n: u32, k: u32, is_fp8: bool) -> *mut c_char {
    let hw = crate::sentinel::HardwareProfile::default();
    let precision = if is_fp8 { Precision::Fp8 } else { Precision::F16 };
    let config = Autotuner::autotune(m, n, k, &hw, precision);
    let json_output = format!(
        "{{\"cta_m\":{},\"cta_n\":{},\"cta_k\":{},\"warps_m\":{},\"warps_n\":{},\"num_stages\":{},\"num_warps\":{}}}",
        config.cta_m, config.cta_n, config.cta_k, config.warps_m, config.warps_n, config.num_stages, config.num_warps
    );
    CString::new(json_output).unwrap().into_raw()
}

/// Performs integer ceiling division (cdiv(a, b)).
#[no_mangle]
pub extern "C" fn y_block_cdiv(a: u32, b: u32) -> u32 {
    if b == 0 {
        return 0;
    }
    (a + b - 1) / b
}

/// The hardware profile this library reads and writes
/// (`sentinel::hw_profile_path`), relative to the working directory unless
/// absolute. The Python package keys its PTX cache on this file, so it must
/// name the one the compiler uses rather than guess it.
///
/// # Safety
/// The returned pointer must be freed using `y_free_string`. It is null only
/// if the path cannot be a C string.
#[no_mangle]
pub unsafe extern "C" fn y_hw_profile_path() -> *mut c_char {
    let path = crate::sentinel::hw_profile_path();
    match CString::new(path.to_string_lossy().into_owned()) {
        Ok(s) => s.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees a string allocated by Y C-API functions.
///
/// # Safety
/// `s` must be a pointer returned by one of Y's C export functions, or null.
#[no_mangle]
pub unsafe extern "C" fn y_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

