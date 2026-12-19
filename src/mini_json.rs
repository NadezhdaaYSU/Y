//! A minimal JSON reader.
//!
//! This crate's `[dependencies]` are deliberately empty, and pulling in serde so
//! the compiler can read a verifying key and an input map would be a poor
//! trade. Only what those two files need is implemented: objects, arrays,
//! strings and numbers. Numbers are kept as their source text, never parsed
//! into a float - field elements routinely exceed 2^53 and `f64` would round
//! them silently.

/// A parsed JSON value. Only what a verifying key needs.
///
/// Hand-rolled because this crate's `[dependencies]` are deliberately empty -
/// pulling in serde so the compiler can read one small fixed-shape file would
/// be a poor trade.
#[derive(Debug, Clone)]
pub enum Json {
    Str(String),
    Num(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
    Other,
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }
    /// A field element, however it was written: `"123"` or `123`.
    pub fn scalar(&self) -> Option<String> {
        match self {
            Json::Str(s) | Json::Num(s) => Some(s.clone()),
            _ => None,
        }
    }
}

pub struct P<'a> {
    pub b: &'a [u8],
    pub i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && (self.b[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    pub fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.b.get(self.i) {
            None => Err("unexpected end of JSON".into()),
            Some(b'{') => {
                self.i += 1;
                let mut out = Vec::new();
                loop {
                    self.ws();
                    match self.b.get(self.i) {
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(out));
                        }
                        Some(b',') => {
                            self.i += 1;
                        }
                        Some(b'"') => {
                            let k = self.string()?;
                            self.ws();
                            if self.b.get(self.i) != Some(&b':') {
                                return Err(format!("expected ':' after key {:?}", k));
                            }
                            self.i += 1;
                            out.push((k, self.value()?));
                        }
                        other => return Err(format!("unexpected {:?} in object", other)),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut out = Vec::new();
                loop {
                    self.ws();
                    match self.b.get(self.i) {
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(out));
                        }
                        Some(b',') => self.i += 1,
                        None => return Err("unterminated array".into()),
                        _ => out.push(self.value()?),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(c) if c.is_ascii_digit() || *c == b'-' => {
                let start = self.i;
                while self
                    .b
                    .get(self.i)
                    .is_some_and(|c| c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                Ok(Json::Num(
                    String::from_utf8_lossy(&self.b[start..self.i]).into_owned(),
                ))
            }
            Some(_) => {
                // true / false / null - not needed, skip the bare word.
                while self.b.get(self.i).is_some_and(|c| c.is_ascii_alphabetic()) {
                    self.i += 1;
                }
                Ok(Json::Other)
            }
        }
    }
    /// The four hex digits of a `\\u` escape.
    fn hex4(&mut self) -> Result<u32, String> {
        let h = self.b.get(self.i..self.i + 4).ok_or("bad \\u escape")?;
        self.i += 4;
        u32::from_str_radix(std::str::from_utf8(h).map_err(|_| "bad \\u escape")?, 16).map_err(|_| "bad \\u escape".to_string())
    }
    fn string(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected string".into());
        }
        self.i += 1;
        // Bytes, decoded as UTF-8 at the end: pushing each byte as a `char`
        // read every byte of a non-ASCII character as a character of its own.
        let mut out: Vec<u8> = Vec::new();
        while let Some(&c) = self.b.get(self.i) {
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|_| "a string that is not UTF-8".to_string()),
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or("bad escape")?;
                    self.i += 1;
                    let ch = match e {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return Err("a lone surrogate in a \\u escape".into());
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err("a lone surrogate in a \\u escape".into());
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            char::from_u32(code).ok_or("a \\u escape that is not a character")?
                        }
                        other => other as char,
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => out.push(c),
            }
        }
        Err("unterminated string".into())
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn string_of(text: &str) -> Result<String, String> {
        match (P { b: text.as_bytes(), i: 0 }).value()? {
            Json::Str(s) => Ok(s),
            other => Err(format!("not a string: {other:?}")),
        }
    }

    /// Non-ASCII text and every escape a run record can hold read back as
    /// written (each byte of a non-ASCII character used to become a
    /// character of its own, and `\u0001` the four characters `u0001`).
    #[test]
    fn strings_read_back_as_written() {
        assert_eq!(string_of("\"çğü/ş.ysu\"").unwrap(), "çğü/ş.ysu");
        assert_eq!(string_of(r#""a\"b\\c\/d""#).unwrap(), "a\"b\\c/d");
        assert_eq!(string_of(r#""\n\t\r\b\f""#).unwrap(), "\n\t\r\u{8}\u{c}");
        assert_eq!(string_of(r#""x\u0001y\u00e7""#).unwrap(), "x\u{1}yç");
        // A character outside the first plane, as a surrogate pair.
        assert_eq!(string_of(r#""\ud83d\ude00""#).unwrap(), "\u{1F600}");
    }

    #[test]
    fn broken_escapes_are_refused() {
        for bad in [r#""\ud83d""#, r#""\ud83dx""#, r#""\ud83d\u0041""#, r#""\ude00""#, r#""\u12""#, r#""\uzzzz""#, "\"\u{1}", "\"\\"] {
            assert!(string_of(bad).is_err(), "{bad:?} was read as {:?}", string_of(bad));
        }
        // Bytes that are not UTF-8.
        let mut p = P { b: b"\"\xff\xfe\"", i: 0 };
        assert!(p.value().is_err());
    }
}
