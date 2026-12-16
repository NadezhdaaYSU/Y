//! The one integer semantics every backend follows (manual 20.1).
//!
//! The type checker and z3 model each integer operator in a type
//! (`type_checker::smt_operand_types`) and require its exact result to fit
//! there; the LLVM backend computes in that type and wraps at its width.
//! Where z3 has no model (an operation whose result does not fit, a shift,
//! signed beside unsigned outside the range both readings agree on, an
//! unsigned operand beside a literal that does not fit it) the LLVM backend's
//! rule is the definition, and z3's model agrees with it wherever z3 has one.
//! This module writes that rule down once for the backends that used their
//! own: PTX, `--emit-cpu` and `--emit-native`. The LLVM backend keeps its own
//! code (`binary_common_type`, `binary_is_unsigned`), so a cross-backend run
//! compares two implementations of the rule; `tests/proof_fuzz.rs` holds a
//! third, written from the manual, as its oracle.
//!
//! The rule, for `a OP b` with OP one of `+ - * / % & | ^ << >>` or a
//! comparison:
//!
//! 1. A literal on its own is an `I32` if it fits one, otherwise an `I64`.
//! 2. Unless OP is a shift: an unsigned operand of at most 32 bits beside a
//!    literal from 0 to that type's maximum makes OP compute in the unsigned
//!    type (`y + 1` with `y: U8` is a `U8` sum).
//! 3. Otherwise OP computes at the wider of the two widths. A shift takes the
//!    left operand's signedness; any other OP is unsigned when both operands
//!    are, or when the unsigned one is at least as wide as the other.
//! 4. Each operand is first extended to that width by its OWN signedness
//!    (Rust's `as`), then OP runs at that width and wraps (two's complement).
//!    `/` truncates toward zero, `%` takes the sign of the dividend, `>>` is
//!    arithmetic for a signed type and logical for an unsigned one.
//! 5. A divisor of 0, the least value of a signed type divided by -1 (`/`
//!    and `%`), and a shift amount outside 0 to the width - 1 (compared
//!    unsigned at the width) stop the program with the line. A literal
//!    divisor above 0 and a literal amount inside the width are not checked.

/// An integer type: its width and signedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IntTy {
    pub bits: u32,
    pub signed: bool,
}

impl IntTy {
    pub const I8: IntTy = IntTy { bits: 8, signed: true };
    pub const I16: IntTy = IntTy { bits: 16, signed: true };
    pub const I32: IntTy = IntTy { bits: 32, signed: true };
    pub const I64: IntTy = IntTy { bits: 64, signed: true };
    pub const U8: IntTy = IntTy { bits: 8, signed: false };
    pub const U16: IntTy = IntTy { bits: 16, signed: false };
    pub const U32: IntTy = IntTy { bits: 32, signed: false };
    pub const U64: IntTy = IntTy { bits: 64, signed: false };

    /// The Y name (`I8` ... `U64`; `usize` is a `U64`).
    pub fn named(name: &str) -> Option<IntTy> {
        Some(match name {
            "I8" | "i8" => Self::I8,
            "I16" | "i16" => Self::I16,
            "I32" | "i32" => Self::I32,
            "I64" | "i64" => Self::I64,
            "U8" | "u8" => Self::U8,
            "U16" | "u16" => Self::U16,
            "U32" | "u32" => Self::U32,
            "U64" | "u64" | "usize" => Self::U64,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match (self.bits, self.signed) {
            (8, true) => "I8",
            (16, true) => "I16",
            (32, true) => "I32",
            (64, true) => "I64",
            (8, false) => "U8",
            (16, false) => "U16",
            (32, false) => "U32",
            _ => "U64",
        }
    }

    /// The Rust type of the same width and signedness.
    pub fn rust(self) -> &'static str {
        match (self.bits, self.signed) {
            (8, true) => "i8",
            (16, true) => "i16",
            (32, true) => "i32",
            (64, true) => "i64",
            (8, false) => "u8",
            (16, false) => "u16",
            (32, false) => "u32",
            _ => "u64",
        }
    }

    pub fn min(self) -> i128 {
        if self.signed { -(1i128 << (self.bits - 1)) } else { 0 }
    }

    pub fn max(self) -> i128 {
        if self.signed { (1i128 << (self.bits - 1)) - 1 } else { (1i128 << self.bits) - 1 }
    }
}

/// The type a literal has on its own (rule 1).
pub fn literal_type(v: i64) -> IntTy {
    if v >= i32::MIN as i64 && v <= i32::MAX as i64 { IntTy::I32 } else { IntTy::I64 }
}

/// One operand of an operator: a value of a known type, or a literal
/// written in the source (`Expr::IntLit`, whose value rule 2 reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Typed(IntTy),
    Literal(i64),
}

impl Operand {
    pub fn ty(self) -> IntTy {
        match self {
            Operand::Typed(t) => t,
            Operand::Literal(v) => literal_type(v),
        }
    }
}

/// The type an operator computes in (rules 2 and 3).
pub fn operation_type(is_shift: bool, l: Operand, r: Operand) -> IntTy {
    if !is_shift {
        let beside = |t: Operand, lit: Operand| match (t, lit) {
            (Operand::Typed(t), Operand::Literal(v)) if !t.signed && t.bits <= 32 && v >= 0 && (v as i128) <= t.max() => Some(t),
            _ => None,
        };
        if let Some(t) = beside(l, r).or_else(|| beside(r, l)) {
            return t;
        }
    }
    let (lt, rt) = (l.ty(), r.ty());
    let bits = lt.bits.max(rt.bits);
    let signed = if is_shift {
        lt.signed
    } else {
        match (!lt.signed, !rt.signed) {
            (true, true) => false,
            (true, false) => lt.bits < rt.bits,
            (false, true) => rt.bits < lt.bits,
            (false, false) => true,
        }
    };
    IntTy { bits, signed }
}

/// The division stop messages, as the LLVM backend prints them (`printf`
/// formats `Y: line %d: division by zero\n` and `Y: line %d: %lld %c -1
/// does not fit in %d bits\n`). A shift's message, `Y: line %d: shift
/// amount %lld is outside 0 to %d\n`, names a value known only at run
/// time, so each backend writes that format itself.
pub fn div_zero_message(line: usize) -> String {
    format!("Y: line {line}: division by zero\n")
}

pub fn div_overflow_message(line: usize, ty: IntTy, op: char) -> String {
    format!("Y: line {line}: {} {op} -1 does not fit in {} bits\n", ty.min(), ty.bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Operand::{Literal as L, Typed as T};

    #[test]
    fn the_rule_on_the_cases_the_manual_names() {
        // Two signed operands: the wider.
        assert_eq!(operation_type(false, T(IntTy::I8), T(IntTy::I8)), IntTy::I8);
        assert_eq!(operation_type(false, T(IntTy::I8), L(1)), IntTy::I32);
        assert_eq!(operation_type(false, T(IntTy::I16), L(2)), IntTy::I32);
        assert_eq!(operation_type(false, T(IntTy::I32), L(3_000_000_000)), IntTy::I64);
        // An unsigned operand beside a literal that fits it.
        assert_eq!(operation_type(false, T(IntTy::U8), L(1)), IntTy::U8);
        assert_eq!(operation_type(false, L(4_294_967_295), T(IntTy::U32)), IntTy::U32);
        assert_eq!(operation_type(false, T(IntTy::U8), L(300)), IntTy::I32);
        assert_eq!(operation_type(false, T(IntTy::U32), L(-1)), IntTy::U32);
        // Not for a shift: `y << 1` is a 32-bit shift, unsigned as `y` is.
        assert_eq!(operation_type(true, T(IntTy::U8), L(1)), IntTy { bits: 32, signed: false });
        assert_eq!(operation_type(true, T(IntTy::U8), T(IntTy::U8)), IntTy::U8);
        assert_eq!(operation_type(true, T(IntTy::I8), T(IntTy::U32)), IntTy::I32);
        // Mixed: the wider; unsigned at equal width.
        assert_eq!(operation_type(false, T(IntTy::U8), T(IntTy::I8)), IntTy::U8);
        assert_eq!(operation_type(false, T(IntTy::I64), T(IntTy::U32)), IntTy::I64);
        assert_eq!(operation_type(false, T(IntTy::I32), T(IntTy::U64)), IntTy::U64);
        assert_eq!(operation_type(false, T(IntTy::U8), T(IntTy::U16)), IntTy::U16);
    }
}
