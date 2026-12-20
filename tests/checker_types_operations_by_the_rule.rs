//! The type checker gives an integer operation the type the backends compute
//! it in (`int_rules`, manual 20.1) when an operand is a call, an array
//! element, a struct field or a shuffle, not only a name or a literal.
//!
//! Before, the checker typed `a + b` as `a`'s type. With `a: U32` and
//! `b: U64` the backends add in `U64`, so `f64_from_bits(a + b)` was refused
//! ("takes a U64, got U32") although it is valid, and `f32_from_bits(a + b)`
//! passed the checker and was refused only by the LLVM backend. Each case
//! below is a pair: the valid program runs and gives the rule's bits; its
//! twin is refused by the checker, naming the rule's type.
use std::path::Path;
use std::process::Command;

use y::{lexer::Lexer, parser::Parser, type_checker::TypeChecker};

#[path = "common/pinned.rs"]
mod pinned;

/// Build `source` natively; on success run it and return its exit status.
fn build_and_run(dir: &Path, name: &str, source: &str) -> Result<i32, String> {
    let src = dir.join(format!("{name}.ysu"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .current_dir(dir)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run Y");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        return Err(text);
    }
    let run = Command::new(&exe).output().expect("run the program");
    Ok(run.status.code().expect("the program exited"))
}

/// The checker's errors for `source`, without a backend.
fn checker_errors(source: &str) -> Vec<String> {
    let program = Parser::new(Lexer::new(source).tokenize())
        .parse_program()
        .expect("source parses");
    let mut checker = TypeChecker::new();
    checker.check_program(&program);
    checker.errors
}

/// `SUM` is replaced by an expression of a `U32` (low word 1) and a `U64`
/// (the bits of 1.0). The rule adds in `U64`, so the bits are those of the
/// F64 just above 1.0, and the program exits 7 when it gets them.
const RUN_F64: &str = r#"
struct P { lo: U32, hi: U64 }
fn lo() -> U32 { return 1; }
fn hi() -> U64 { return 4607182418800017408; }
fn main() -> I32 {
    let p = P { lo: 1, hi: 4607182418800017408 };
    let a: [U32; 2] = {};
    let b: [U64; 2] = {};
    a[1] = 1;
    b[1] = 4607182418800017408;
    let f: F64 = f64_from_bits(SUM);
    let bits: U64 = f64_to_bits(f);
    if bits == 4607182418800017409 { return 7; }
    return 1;
}
"#;

const SUMS: [(&str, &str); 3] = [
    ("call", "lo() + hi()"),
    ("index", "a[1] + b[1]"),
    ("field", "p.lo + p.hi"),
];

#[test]
fn an_operation_on_calls_elements_and_fields_has_the_rules_type() {
    let dir = pinned::pinned_scratch("checker_rule_types", pinned::SM_PINNED);
    for (name, sum) in SUMS {
        let source = RUN_F64.replace("SUM", sum);
        match build_and_run(&dir, name, &source) {
            Ok(7) => {}
            Ok(code) => panic!("{name}: `f64_from_bits({sum})` ran but exited {code}, not 7"),
            Err(text) => panic!("{name}: `f64_from_bits({sum})` was refused:\n{text}"),
        }
    }
}

#[test]
fn a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker() {
    for (name, sum) in SUMS {
        let source = RUN_F64
            .replace("let f: F64 = f64_from_bits(SUM);", &format!("let g: F32 = f32_from_bits({sum});"))
            .replace("let bits: U64 = f64_to_bits(f);", "let bits: U64 = 0;");
        let errors = checker_errors(&source);
        assert!(
            errors.iter().any(|e| e.contains("`f32_from_bits` takes a U32, got U64")),
            "{name}: `f32_from_bits({sum})` was not refused as a U64, got: {errors:?}"
        );
    }
    // A `U32` beside a literal it can hold stays a `U32` (rule 2).
    for (name, sum) in [("call", "lo() + 1"), ("index", "a[1] + 1"), ("field", "p.lo + 1")] {
        let source = RUN_F64.replace("SUM", sum);
        let errors = checker_errors(&source);
        assert!(
            errors.iter().any(|e| e.contains("`f64_from_bits` takes a U64, got U32")),
            "{name}: `f64_from_bits({sum})` was not refused as a U32, got: {errors:?}"
        );
    }
    // A `U16` beside a literal it can hold stays a `U16` (rule 2), not an `I32`.
    let errors = checker_errors(
        "struct Q { w: U16 }\nfn main() -> I32 {\n    let q = Q { w: 1 };\n    \
         let g: F32 = f32_from_bits(q.w + 1);\n    return 0;\n}\n",
    );
    assert!(
        errors.iter().any(|e| e.contains("`f32_from_bits` takes a U32, got U16")),
        "`q.w + 1` with a U16 field was not typed U16, got: {errors:?}"
    );
}

/// An enum's `tag` is an `I32` and a field of a struct literal has its
/// declared type. The LLVM backend built neither form before 2026-12-20
/// (tests/llvm_fields_of_values.rs); both now run with the rule's bits.
#[test]
fn an_enum_tag_and_a_literal_field_have_their_types_in_an_operation() {
    let program = |conversion: &str| {
        format!(
            "enum E {{ A, B }}\nstruct P {{ lo: U32, hi: U64 }}\n\
             fn main() -> I32 {{\n    let e = E::B;\n    let w: U64 = 4607182418800017408;\n    \
             {conversion}\n    return 0;\n}}\n"
        )
    };
    let dir = pinned::pinned_scratch("checker_rule_types_tag_field", pinned::SM_PINNED);
    for (name, operand) in [("tag", "e.tag"), ("literal_field", "P { lo: 1, hi: 2 }.lo")] {
        // `e.tag` is 1 (E::B) and the field is 1: the sum is the F64 just
        // above 1.0, as in RUN_F64.
        let run = program(&format!(
            "let f: F64 = f64_from_bits({operand} + w);\n    \
             if f64_to_bits(f) == 4607182418800017409 {{ return 7; }}"
        ));
        assert!(checker_errors(&run).is_empty(), "`{operand} + w` was not typed U64: {:?}", checker_errors(&run));
        match build_and_run(&dir, name, &run) {
            Ok(7) => {}
            Ok(code) => panic!("{name}: `f64_from_bits({operand} + w)` ran but exited {code}, not 7"),
            Err(text) => panic!("{name}: `f64_from_bits({operand} + w)` was refused:\n{text}"),
        }
        let narrow = checker_errors(&program(&format!("let g: F32 = f32_from_bits({operand} + w);")));
        assert!(
            narrow.iter().any(|e| e.contains("`f32_from_bits` takes a U32, got U64")),
            "`f32_from_bits({operand} + w)` was not refused as a U64: {narrow:?}"
        );
    }
}

#[test]
fn a_shuffle_has_its_sources_type_in_an_operation() {
    let kernel = |conversion: &str| {
        format!(
            "kernel k(X: GlobalMemory<F64>) {{\n\
             \x20   let v: U32 = 1;\n\
             \x20   let w: U64 = 4607182418800017408;\n\
             \x20   {conversion}\n\
             }}\nfn main() {{}}\n"
        )
    };
    let ok = checker_errors(&kernel("let f: F64 = f64_from_bits(shfl_sync_idx(v, 0) + w);"));
    assert!(ok.is_empty(), "a U32 shuffle beside a U64 was not typed U64: {ok:?}");
    let narrow = checker_errors(&kernel("let g: F32 = f32_from_bits(shfl_sync_idx(v, 0) + w);"));
    assert!(
        narrow.iter().any(|e| e.contains("`f32_from_bits` takes a U32, got U64")),
        "the narrow twin was not refused as a U64: {narrow:?}"
    );
}
