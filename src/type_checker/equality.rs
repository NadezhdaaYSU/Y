//! What `==`, `!=` and a literal in a `match` can compare (2026-12-29).
//!
//! Three comparisons compiled and answered wrongly without a word:
//!
//! * `s == "ab"` of two `String`s compared where the texts are stored. Every
//!   literal is stored anew, so equal texts were unequal, and
//!   `match s { "ab" => .. }` never took its arm.
//! * `==` of two enum values compared the variants alone: with
//!   `enum E { A(I32), B }`, `E::A(3) == E::A(4)` was true.
//! * a pattern outside the type of the value was cut to that type:
//!   `match c { 300 => .. }` took its arm for a `U8` of 44, where
//!   `c == 300` is false.
//!
//! `==` of vectors and maps compared the handles, and `==` of structs and
//! arrays, or a pattern of another type, reached clang as invalid IR. Each is
//! refused here by name.

use super::*;

impl TypeChecker {
    /// `op` is `==` or `!=` and both operands have type `ty`.
    pub(super) fn check_can_be_equal(&mut self, op: &BinaryOp, ty: &SemanticType, sides: [&Expr; 2], span: &Span) {
        let sign = if matches!(op, BinaryOp::Eq) { "==" } else { "!=" };
        let name = Self::type_name(ty);
        let instead = match ty {
            SemanticType::Primitive(p) if p == "String" => {
                "it would compare where the texts are stored, not the texts. Write `ystr_eq_cstr(a, b)`".to_string()
            }
            SemanticType::Primitive(p) if self.structs.contains_key(p) => "compare the fields".to_string(),
            SemanticType::Primitive(p) if self.enums.contains_key(p) => {
                // Against a variant that holds nothing, the variant is all
                // there is to compare.
                let holds = |variant: &str| {
                    self.enums[p].variants.iter().any(|v| v.name == variant && v.fields.is_some())
                };
                let bare = |e: &Expr| matches!(e, Expr::Path { member, .. } if !holds(member));
                if !self.enums[p].variants.iter().any(|v| v.fields.is_some()) || sides.into_iter().any(bare) {
                    return;
                }
                "it would compare the variants and not what they hold. Use `match`".to_string()
            }
            SemanticType::Vector(..) | SemanticType::Map(..) => {
                "it would compare the handles, not what they hold. Compare the elements".to_string()
            }
            SemanticType::Array { .. } | SemanticType::BlockTile { .. } => "compare the elements".to_string(),
            _ => return,
        };
        self.errors.push(format!("Line {}: `{sign}` on two `{name}` values: {instead}.", span.line));
    }

    /// `literal =>` in `match` on a value of type `ty`.
    pub(super) fn check_literal_pattern(&mut self, literal: &Expr, ty: &SemanticType, span: &Span) {
        let SemanticType::Primitive(p) = ty else {
            if *ty != SemanticType::Unknown {
                self.errors.push(format!(
                    "Line {}: `match` on `{}` takes a name or `_`, not a literal.",
                    span.line,
                    Self::type_name(ty)
                ));
            }
            return;
        };
        let problem = if let Some(int) = crate::int_rules::IntTy::named(p) {
            let (low, high) = match (int.signed, int.bits) {
                (true, bits) => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
                (false, bits) => (0, (1i128 << bits) - 1),
            };
            match literal {
                Expr::IntLit(v, _) if (low..=high).contains(&i128::from(*v)) => return,
                Expr::IntLit(v, _) => format!("`{v}` is outside `{p}` ({low} to {high}), so this arm would never run"),
                _ => format!("`match` on `{p}` takes integer literals"),
            }
        } else {
            match (p.as_str(), literal) {
                ("F16" | "F32" | "F64" | "f16" | "f32" | "f64", Expr::FloatLit(..))
                | ("bool" | "Bool", Expr::BoolLit(..))
                | ("char", Expr::CharLit(..)) => return,
                ("F16" | "F32" | "F64" | "f16" | "f32" | "f64", _) => {
                    format!("`match` on `{p}` takes literals with a point, such as `1.0`")
                }
                ("bool" | "Bool", _) => format!("`match` on `{p}` takes `true` and `false`"),
                ("char", _) => "`match` on `char` takes character literals, such as `'a'`".to_string(),
                ("String", _) => "`match` on `String` would compare where the texts are stored, not the texts. \
                                  Use `if ystr_eq_cstr(s, \"..\")`"
                    .to_string(),
                _ if self.enums.contains_key(p) => {
                    format!("`match` on the enum `{p}` takes its variants, such as `{p}::{}`", self.enums[p].variants.first().map_or("..", |v| v.name.as_str()))
                }
                _ => format!("`match` on `{p}` takes a name or `_`, not a literal"),
            }
        };
        self.errors.push(format!("Line {}: {problem}.", span.line));
    }
}
