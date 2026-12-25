//! The checker's rules for `Interval` and `Tribool` (`crate::interval`).
//!
//! An `Interval` combines only with another `Interval` or a literal (which is
//! the smallest interval holding the decimal it spells); an F64 value beside
//! one is refused, since `x + v` would have to decide whether `v` stands for
//! itself or for the real it was rounded from. `+ - * /` give an `Interval`,
//! the six comparisons a `Tribool`. A `Tribool` is used only through
//! `certainly(c)` and `possibly(c)`: an `if` on it, and every operator, are
//! refused, since any of them would have to guess a bool for `unknown`.
//!
//! Stage 1 holds intervals in locals, parameters and results. A struct field,
//! an array, a vector, a reference, a buffer element, a constant and a kernel
//! parameter of either type are refused by name.
use super::*;
use crate::float_math::Arg;
use crate::reproducible::Fw;
use crate::interval::{builtin_signature, literal_bounds, refused_function_message, INTERVAL, REFUSED_FUNCTIONS, TRIBOOL};

pub(super) fn is_interval(t: &SemanticType) -> bool {
    matches!(t, SemanticType::Primitive(p) if p == INTERVAL)
}

pub(super) fn is_tribool(t: &SemanticType) -> bool {
    matches!(t, SemanticType::Primitive(p) if p == TRIBOOL)
}

/// "an `Interval`" or "a `Tribool`".
pub(super) fn a_type(t: &SemanticType) -> &'static str {
    if is_interval(t) { "an `Interval`" } else { "a `Tribool`" }
}

fn op_text(op: &BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Mod => "%",
        BinaryOp::Eq => "==",
        BinaryOp::NotEq => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Gt => ">",
        BinaryOp::Le => "<=",
        BinaryOp::Ge => ">=",
        BinaryOp::And => "&&",
        BinaryOp::Or => "||",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitOr => "|",
        BinaryOp::BitXor => "^",
        BinaryOp::Shl => "<<",
        BinaryOp::Shr => ">>",
    }
}

/// The name of an `Interval` or `Tribool` nested inside a compound type.
fn nested_interval_name(ty: &Type) -> Option<&'static str> {
    let named = |t: &Type| match t {
        Type::Ident(n, _) | Type::Primitive(n, _) if n == INTERVAL => Some(INTERVAL),
        Type::Ident(n, _) | Type::Primitive(n, _) if n == TRIBOOL => Some(TRIBOOL),
        _ => None,
    };
    match ty {
        Type::Array { element, .. } | Type::BlockTile { element, .. } => {
            named(element).or_else(|| nested_interval_name(element))
        }
        Type::Reference { inner, .. } => named(inner).or_else(|| nested_interval_name(inner)),
        Type::Generic { args, .. } => args.iter().find_map(|a| match a {
            GenericArg::Type(t) => named(t).or_else(|| nested_interval_name(t)),
            _ => None,
        }),
        _ => None,
    }
}

impl TypeChecker {
    /// The reserved names: a program's own type of either name would make
    /// `let x: Interval` mean two things.
    pub(super) fn refuse_reserved_type_name(&mut self, name: &str, what: &str, line: usize) {
        if name == INTERVAL || name == TRIBOOL {
            self.errors.push(format!(
                "Line {line}: {what} `{name}`: `{name}` is a built-in type of Y. Choose another name."
            ));
        }
    }

    /// Refuse an `Interval` or `Tribool` inside an array, reference, vector,
    /// buffer or tile type.
    pub(super) fn refuse_nested_interval(&mut self, ty: &Type) {
        if let Some(name) = nested_interval_name(ty) {
            self.errors.push(format!(
                "Line {}: `{}` inside an array, reference, vector or buffer type is not supported: \
                 Y holds an {} in a local, a parameter or a function result only.",
                ty_line(ty),
                name,
                name
            ));
        }
    }

    /// Refuse a field, constant or kernel parameter of either type.
    pub(super) fn refuse_interval_slot(&mut self, ty: &SemanticType, what: &str, line: usize) {
        if is_interval(ty) || is_tribool(ty) {
            self.errors.push(format!(
                "Line {line}: {what} of type `{}` is not supported: Y holds an {} in a local, a \
                 parameter of a `fn` or a function result only.",
                Self::semantic_type_name(ty),
                Self::semantic_type_name(ty)
            ));
        }
    }

    /// The whole answer for a binary operator with an `Interval` or a
    /// `Tribool` operand; `None` when it has neither.
    pub(super) fn interval_binary(
        &mut self,
        op: &BinaryOp,
        lhs: &SemanticType,
        rhs: &SemanticType,
        span: &Span,
    ) -> Option<SemanticType> {
        let (li, ri) = (is_interval(lhs), is_interval(rhs));
        if is_tribool(lhs) || is_tribool(rhs) {
            self.errors.push(format!(
                "Line {}: `{}` on a Tribool: a Tribool may be unknown, and no operator decides what \
                 unknown should become. Test it with certainly(c) or possibly(c), which give a bool.",
                span.line,
                op_text(op)
            ));
            return Some(SemanticType::Unknown);
        }
        if !li && !ri {
            return None;
        }
        if !(li && ri) {
            let other = if li { rhs } else { lhs };
            if *other != SemanticType::Unknown {
                self.errors.push(format!(
                    "Line {}: an Interval `{}` a `{}`: both operands must be intervals. Write \
                     interval(v, v) for an F64 value v; a literal such as 0.1 is taken as the smallest \
                     interval holding it.",
                    span.line,
                    op_text(op),
                    Self::semantic_type_name(other)
                ));
            }
        }
        Some(match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => SemanticType::Primitive(INTERVAL.into()),
            BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                SemanticType::Primitive(TRIBOOL.into())
            }
            _ => {
                self.errors.push(format!(
                    "Line {}: `{}` is not defined on intervals: they have `+ - * /`, unary `-` and the \
                     six comparisons (which give a Tribool).",
                    span.line,
                    op_text(op)
                ));
                SemanticType::Unknown
            }
        })
    }

    /// A unary operator on an `Interval` or `Tribool`: `-x` on an interval
    /// only.
    pub(super) fn interval_unary(&mut self, op: &UnaryOp, operand: &SemanticType, span: &Span) {
        let refused = match op {
            UnaryOp::Not => is_interval(operand) || is_tribool(operand),
            UnaryOp::Neg => is_tribool(operand),
            _ => false,
        };
        if refused {
            let sym = if matches!(op, UnaryOp::Not) { "!" } else { "-" };
            let what = if is_tribool(operand) {
                "a Tribool may be unknown, and no operator decides what unknown should become; test \
                 it with certainly(c) or possibly(c)"
            } else {
                "an interval has unary `-` only"
            };
            self.errors.push(format!("Line {}: `{sym}` on a `{}`: {what}.", span.line,
                Self::semantic_type_name(operand)));
        }
    }

    /// `e` as an argument of a float function (`crate::float_math`), typed
    /// as far as its form and the names in it say, without checking it.
    pub(super) fn float_arg(&self, e: &Expr) -> Arg {
        crate::float_math::arg_type(e, &|e| match self.known_expr_type(e) {
            Some(t) => Self::float_arg_of(&t),
            None => Arg::Unknown,
        })
    }

    /// The float type of the first operand of `e` that has one, `e` being
    /// arithmetic: what a literal beside it is.
    pub(super) fn float_operand_type(&self, e: &Expr) -> Option<Fw> {
        match e {
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => self.float_operand_type(operand),
            Expr::BinaryOp { op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div, left, right, .. } => {
                self.float_operand_type(left).or_else(|| self.float_operand_type(right))
            }
            _ => match self.float_arg(e) {
                Arg::Float(t) => Some(t),
                _ => None,
            },
        }
    }

    /// Whether `e` is a kernel buffer's element, whose type is not known
    /// here, or arithmetic on one, or a float function of one.
    fn reads_untyped_element(&self, e: &Expr) -> bool {
        match e {
            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } => self.reads_untyped_element(operand),
            Expr::BinaryOp { op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div, left, right, .. } => {
                self.reads_untyped_element(left) || self.reads_untyped_element(right)
            }
            Expr::Index { base, .. } => match &**base {
                Expr::Ident(n, _) => matches!(self.lookup_var(n), Some(SemanticType::Unknown)),
                _ => false,
            },
            Expr::Call { func, args, .. } => match &**func {
                Expr::Ident(n, _) if crate::float_math::arity(n).is_some() && !self.functions.contains_key(n) => {
                    args.iter().any(|a| self.reads_untyped_element(a))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// The argument `a` of a float function or print, checked, and its type.
    /// A literal is of the type `shared`. In `exp(0.5 * A[i])`, with `A` a
    /// kernel's buffer, the literal alone has a type here (F32, for want of
    /// another), which says nothing of `A`: the backend decides.
    fn check_float_arg(&mut self, a: &Expr, shared: Option<&SemanticType>) -> (Arg, SemanticType) {
        let literal = crate::float_math::literal_arg(a);
        let got = self.check_expr_with_expected(a, if literal.is_some() { shared } else { None });
        self.reject_transfer_escape(&got, &a.span(), "as a function argument");
        let kind = match literal {
            Some(l) => l,
            None if self.float_operand_type(a).is_none() && self.reads_untyped_element(a) => Arg::Unknown,
            None => Self::float_arg_of(&got),
        };
        (kind, got)
    }

    pub(super) fn float_arg_of(t: &SemanticType) -> Arg {
        match t {
            SemanticType::Unknown => Arg::Unknown,
            SemanticType::Primitive(p) => Arg::of_type_name(p),
            other => Arg::Other(format!("`{}`", Self::semantic_type_name(other))),
        }
    }

    /// What to write instead, when `let x: want = e;` has the wrong type
    /// because of the square root or other float function `e` calls.
    pub(super) fn float_let_hint(&self, e: &Expr, want: &SemanticType) -> String {
        let Expr::Call { func, args, .. } = e else { return String::new() };
        let Expr::Ident(name, _) = &**func else { return String::new() };
        let number = matches!(Self::float_arg_of(want), Arg::Float(_));
        if self.functions.contains_key(name) || !number {
            return String::new();
        }
        if matches!(name.as_str(), "sqrtf" | "math_sqrt") {
            return format!(" (`{name}` takes and gives an F32; `sqrt` takes and gives an F32 or an F64)");
        }
        let literals = args.iter().all(|a| crate::float_math::literal_arg(a).is_some());
        if crate::float_math::arity(name).is_some() && literals {
            return format!(
                " (`{name}` of a literal is the interval function; for a number, bind the literal to a typed `let` \
                 first)"
            );
        }
        String::new()
    }

    /// A call of a float function when the program defines no function of
    /// that name: the call's type, or `None` if it is no such call, the
    /// interval built-in of the same name included.
    pub(super) fn check_float_call(&mut self, name: &str, args: &[Expr], span: &Span) -> Option<SemanticType> {
        use crate::float_math::{meaning, Meaning};
        crate::float_math::arity(name)?;
        let guess: Vec<Arg> = args.iter().map(|a| self.float_arg(a)).collect();
        let first = meaning(name, &guess);
        if first == Ok(Meaning::Interval) {
            return None;
        }
        // A literal beside typed arguments is of their type.
        let shared = match first {
            Ok(Meaning::Float(t)) => Some(SemanticType::Primitive(t.name().into())),
            _ => None,
        };
        let mut types = Vec::new();
        let kinds: Vec<Arg> = args
            .iter()
            .map(|a| {
                let (kind, got) = self.check_float_arg(a, shared.as_ref());
                types.push(got);
                kind
            })
            .collect();
        Some(match meaning(name, &kinds) {
            Ok(Meaning::Interval) => return self.check_interval_args(name, args, Some(&types), span),
            Ok(Meaning::Float(t)) => SemanticType::Primitive(t.name().into()),
            Ok(Meaning::Open) => SemanticType::Unknown,
            Err(why) => {
                self.errors.push(format!("Line {}: {}.", span.line, why));
                SemanticType::Unknown
            }
        })
    }

    /// `print_f32(x)` or `print_f64(x)`, when the program defines no function
    /// of that name.
    pub(super) fn check_float_print(&mut self, name: &str, args: &[Expr], span: &Span) -> Option<SemanticType> {
        use crate::float_math::{print_refusal, print_type};
        let own = SemanticType::Primitive(print_type(name)?.name().into());
        let kinds: Vec<Arg> = args
            .iter()
            .map(|a| self.check_float_arg(a, Some(&own)).0)
            .collect();
        if let Some(why) = print_refusal(name, &kinds) {
            self.errors.push(format!("Line {}: {}.", span.line, why));
        }
        Some(SemanticType::Void)
    }

    /// A call of an interval built-in (`crate::interval::builtin_signature`),
    /// or of a function refused on intervals, when the program defines no
    /// function of that name: the call's type, or `None` if it is neither.
    pub(super) fn check_interval_call(&mut self, name: &str, args: &[Expr], span: &Span) -> Option<SemanticType> {
        self.check_interval_args(name, args, None, span)
    }

    /// `check_interval_call`; `typed` holds the arguments' types if they have
    /// been checked already.
    fn check_interval_args(
        &mut self,
        name: &str,
        args: &[Expr],
        typed: Option<&[SemanticType]>,
        span: &Span,
    ) -> Option<SemanticType> {
        if let Some((params, result)) = builtin_signature(name) {
            if args.len() != params.len() {
                let takes = match params.len() {
                    0 => "no arguments".to_string(),
                    1 => format!("one {}", params[0]),
                    _ => format!("({})", params.join(", ")),
                };
                self.errors.push(format!(
                    "Line {}: `{}` takes {}, got {} argument(s).",
                    span.line, name, takes, args.len()
                ));
            }
            for (i, arg) in args.iter().enumerate() {
                let Some(&want) = params.get(i) else {
                    if typed.is_none() {
                        self.check_expr(arg);
                    }
                    continue;
                };
                let want_ty = SemanticType::Primitive(want.into());
                if want == "F64" && literal_bounds(arg).is_some() {
                    // A literal end is rounded outward from its decimal.
                    self.check_expr_with_expected(arg, Some(&want_ty));
                    continue;
                }
                if want == "F64" && Self::is_literal_only(arg) {
                    self.check_expr_with_expected(arg, Some(&want_ty));
                    self.errors.push(format!(
                        "Line {}: argument {} of `{}` is arithmetic on literals, which F64 would \
                         round to nearest, so the interval might not hold the real it spells. Write \
                         one literal (rounded outward exactly), or compute with intervals: \
                         `interval(0.1, 0.1) + interval(0.2, 0.2)`.",
                        arg.span().line, i + 1, name
                    ));
                    continue;
                }
                let got = match typed.and_then(|t| t.get(i)) {
                    Some(t) if !Self::is_literal_only(arg) => t.clone(),
                    _ => self.check_expr_with_expected(arg, Some(&want_ty)),
                };
                let same = matches!((&got, want), (SemanticType::Primitive(g), w) if g.eq_ignore_ascii_case(w));
                if got != SemanticType::Unknown && !same {
                    let hint = match want {
                        "F64" => " (convert with `as F64`)",
                        "I32" => " (convert with `as I32`)",
                        _ if name == "tan" => {
                            " (Y has `tan` only on intervals, which hold the true value: write \
                             `tan(interval(v, v))` and read `lo`/`hi`)"
                        }
                        _ => "",
                    };
                    self.errors.push(format!(
                        "Line {}: argument {} of `{}` must be a {}, got `{}`{}.",
                        arg.span().line,
                        i + 1,
                        name,
                        want,
                        Self::semantic_type_name(&got),
                        hint
                    ));
                }
            }
            // Two literal ends out of order: the result would be NaI every
            // time the program runs, so it is refused where it is written.
            if name == "interval" && args.len() == 2 {
                if let (Some(Ok((lo, _))), Some(Ok((_, hi)))) = (literal_bounds(&args[0]), literal_bounds(&args[1])) {
                    if lo > hi {
                        self.errors.push(format!(
                            "Line {}: `interval` with a low end above its high end is not an interval \
                             (it would be NaI every time). Write the smaller end first.",
                            span.line
                        ));
                    }
                }
            }
            return Some(SemanticType::Primitive(result.into()));
        }
        if REFUSED_FUNCTIONS.contains(&name)
            && args.iter().any(|a| self.known_expr_type(a).is_some_and(|t| is_interval(&t)))
        {
            for arg in args {
                self.check_expr(arg);
            }
            self.errors.push(format!("Line {}: {}", span.line, refused_function_message(name)));
            return Some(SemanticType::Unknown);
        }
        None
    }

    /// The result type of an interval built-in's or a float function's call,
    /// for `known_expr_type`.
    pub(super) fn interval_call_type(&self, name: &str, args: &[Expr]) -> Option<SemanticType> {
        use crate::float_math::{arity, meaning, Meaning};
        if self.functions.contains_key(name) {
            return None;
        }
        if arity(name).is_some() {
            let kinds: Vec<Arg> = args.iter().map(|a| self.float_arg(a)).collect();
            return match meaning(name, &kinds) {
                Ok(Meaning::Interval) => Some(SemanticType::Primitive(INTERVAL.into())),
                Ok(Meaning::Float(t)) => Some(SemanticType::Primitive(t.name().into())),
                Ok(Meaning::Open) | Err(_) => None,
            };
        }
        builtin_signature(name).map(|(_, r)| SemanticType::Primitive(r.into()))
    }
}

fn ty_line(ty: &Type) -> usize {
    match ty {
        Type::Primitive(_, s) | Type::Ident(_, s) => s.line,
        Type::Generic { span, .. } | Type::Array { span, .. } | Type::Reference { span, .. }
        | Type::BlockTile { span, .. } | Type::Func { span, .. } => span.line,
    }
}
