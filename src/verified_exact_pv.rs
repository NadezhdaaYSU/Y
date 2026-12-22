//! Artifact identity for the offline-validated `exact_pv` cubin.
//!
//! A receipt is produced only after successful translation validation by
//! `tools/ptxas_tval/exact_pv_artifact.py`. This is a trusted local build
//! receipt, not an authenticated proof: its producer and initial storage
//! remain trusted, as do the existing validator, disassembler and ISA model.
//! Opening pins the receipt, and every load rechecks all artifact hashes.
//! A fixed full-PTX subject pin also limits this API to the text
//! proofs/ExactPvPtxLaunch.v is about (comments and spacing aside): run by
//! proofs/PtxSubset.v's semantics, that text stores the source's sums for
//! every launch that meets the contract there. The semantics is checked
//! against the GPU, not proved, and the validator is still trusted.
//! The exact checked in-memory cubin bytes are handed to the CUDA driver.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const RECEIPT: &str = "receipt.txt";
const KEYS: [&str; 10] = [
    "format",
    "entry",
    "target",
    "optimization",
    "validator",
    "verdict",
    "obligations",
    "ptx_sha256",
    "sass_sha256",
    "cubin_sha256",
];

/// A nonempty launch domain for the fixed proved exact_pv subject.
///
/// These checks imply the arithmetic theorem's input-index and accumulator
/// premises, and the separate output-index licence, and with the buffer checks
/// they imply the contract of ExactPvPtxLaunch.v (a test here compares the two).
/// They do not prove hardware execution. T = 0 is deliberately rejected:
/// ExactPvExact's capstone and that contract require T >= 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactPvShape {
    batch: i32,
    queries: i32,
    keys: i32,
    depth: i32,
    elements: [i32; 3],
    bytes: [usize; 3],
}

impl ExactPvShape {
    pub fn new(batch: i64, queries: i64, keys: i64, depth: i64) -> Result<Self, String> {
        let mut dims = [0i32; 4];
        for (i, (name, value)) in [("B", batch), ("Q", queries), ("T", keys), ("D", depth)]
            .into_iter().enumerate()
        {
            if value <= 0 || value > i32::MAX as i64 {
                return Err(format!("checked exact_pv requires 1 <= {name} <= i32::MAX"));
            }
            dims[i] = value as i32;
        }
        // Compute outside the parameter width before narrowing any product.
        let (b, q, t, d) = (batch as u128, queries as u128, keys as u128, depth as u128);
        let products = [b * q * t, b * t * d, b * q * d];
        let mut elements = [0i32; 3];
        let mut bytes = [0usize; 3];
        for (i, count) in products.into_iter().enumerate() {
            if count > i32::MAX as u128 {
                return Err(format!("checked exact_pv {} element count exceeds i32::MAX",
                    ["P", "V", "Out"][i]));
            }
            elements[i] = count as i32;
            bytes[i] = usize::try_from(count * [4u128, 1, 8][i])
                .map_err(|_| "checked exact_pv byte extent exceeds host size width")?;
        }
        if t * (u32::MAX as u128) * 128 > i64::MAX as u128 {
            return Err("checked exact_pv contraction exceeds the full-domain i64 accumulator licence".into());
        }
        Ok(Self { batch: dims[0], queries: dims[1], keys: dims[2], depth: dims[3], elements, bytes })
    }

    /// B, Q, T, D in the mathematical source's order.
    pub fn dimensions(self) -> [i32; 4] {
        [self.batch, self.queries, self.keys, self.depth]
    }

    /// P:u32, V:i8, Out:i64 element extents passed to the masked accesses.
    pub fn element_counts(self) -> [i32; 3] { self.elements }

    pub fn required_bytes(self) -> [usize; 3] { self.bytes }

    pub fn grid(self) -> (u32, u32, u32) { (self.queries as u32, self.batch as u32, 1) }

    /// The subject has no d < D guard: rounding this block size up is unsafe.
    pub fn block(self) -> (u32, u32, u32) { (self.depth as u32, 1, 1) }

    pub(crate) fn scalar_parameters(self) -> [i32; 6] {
        [self.keys, self.depth, self.queries, self.elements[0], self.elements[1], self.elements[2]]
    }
}

/// Check live byte spans after ownership has established real allocations.
/// P and V are read-only and may alias; output must not overlap either input.
pub(crate) fn check_launch_buffers(shape: ExactPvShape, buffers: [(u64, usize); 3]) -> Result<(), String> {
    let mut spans = [(0u64, 0u64); 3];
    for (i, (address, available)) in buffers.into_iter().enumerate() {
        let name = ["P", "V", "Out"][i];
        if address == 0 || address % [4u64, 1, 8][i] != 0 {
            return Err(format!("checked exact_pv {name} pointer is null or misaligned"));
        }
        if available < shape.bytes[i] {
            return Err(format!("checked exact_pv {name} allocation is shorter than its live byte extent"));
        }
        let extent = u64::try_from(shape.bytes[i])
            .map_err(|_| "checked exact_pv byte extent exceeds device address width")?;
        let end = address.checked_add(extent)
            .ok_or_else(|| format!("checked exact_pv {name} live address range wraps"))?;
        spans[i] = (address, end);
    }
    let out = spans[2];
    for (i, input) in spans[..2].iter().enumerate() {
        if input.0 < out.1 && out.0 < input.1 {
            return Err(format!("checked exact_pv Out overlaps the live {} input", ["P", "V"][i]));
        }
    }
    Ok(())
}

/// A validated artifact bundle whose identity cannot be changed by its caller.
///
/// Use `CudaContext::load_checked_exact_pv` and `launch_checked_exact_pv` for
/// execution inside the checked domain. `load_verified_exact_pv` checks the
/// artifact alone; ordinary `load_ptx` conveys neither claim.
#[derive(Debug)]
pub struct ValidatedExactPv {
    directory: PathBuf,
    receipt_bytes: Vec<u8>,
    ptx_sha256: String,
    sass_sha256: String,
    cubin_sha256: String,
}

impl ValidatedExactPv {
    /// Open a successful trusted build receipt and check its artifact hashes.
    /// `expected_ptx_sha256` additionally binds the bundle to a caller's source
    /// compilation, rather than accepting any locally validated exact_pv PTX.
    pub fn open(
        bundle_dir: impl AsRef<Path>,
        expected_ptx_sha256: Option<&str>,
    ) -> Result<Self, String> {
        let directory = fs::canonicalize(bundle_dir.as_ref())
            .map_err(|e| format!("cannot identify exact_pv bundle: {e}"))?;
        let receipt_bytes = read(&directory, RECEIPT)?;
        let receipt = parse_receipt(&receipt_bytes)?;
        if let Some(expected) = expected_ptx_sha256 {
            if !is_digest(expected) || expected != receipt["ptx_sha256"] {
                return Err("exact_pv PTX does not match the expected SHA-256".into());
            }
        }
        let artifact = Self {
            directory,
            ptx_sha256: receipt["ptx_sha256"].to_owned(),
            sass_sha256: receipt["sass_sha256"].to_owned(),
            cubin_sha256: receipt["cubin_sha256"].to_owned(),
            receipt_bytes,
        };
        artifact.checked_cubin()?;
        Ok(artifact)
    }

    pub fn cubin_sha256(&self) -> &str {
        &self.cubin_sha256
    }

    /// Read once, check once, and return the same owned bytes for loading.
    /// No path is reopened by the driver, closing a hash/load file race.
    pub(crate) fn checked_cubin(&self) -> Result<Vec<u8>, String> {
        if read(&self.directory, RECEIPT)? != self.receipt_bytes {
            return Err("exact_pv validation receipt changed after opening".into());
        }
        for (file, digest) in [
            ("exact_pv.ptx", &self.ptx_sha256),
            ("exact_pv.sass", &self.sass_sha256),
        ] {
            let bytes = read(&self.directory, file)?;
            check_digest(file, &bytes, digest)?;
            if file == "exact_pv.ptx" {
                require_proved_subject(&bytes)?;
            }
        }
        let cubin = read(&self.directory, "exact_pv.cubin")?;
        check_digest("exact_pv.cubin", &cubin, &self.cubin_sha256)?;
        identify_cubin(&cubin)?;
        Ok(cubin)
    }
}

/// Full identity of the text proofs/ExactPvPtxLaunch.v is about, comments and
/// spacing aside. tests/exact_pv_certificate.rs checks the pin is that text's
/// hash. This function's own reading of the PTX is not proved.
fn require_proved_subject(bytes: &[u8]) -> Result<(), String> {
    let mut clean = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            clean.push(b' ');
        } else if bytes[i..].starts_with(b"/*") {
            i += 2;
            while i < bytes.len() && !bytes[i..].starts_with(b"*/") {
                i += 1;
            }
            if i == bytes.len() {
                return Err("unterminated exact_pv PTX comment".into());
            }
            i += 2;
            clean.push(b' ');
        } else {
            // The proved subject contains no quoted directives or non-ASCII
            // tokens. Refuse them rather than parsing a different language.
            if !bytes[i].is_ascii() || bytes[i] == b'"' || bytes[i] == 0 {
                return Err("exact_pv PTX token outside the proved subject".into());
            }
            clean.push(bytes[i]);
            i += 1;
        }
    }
    let text = std::str::from_utf8(&clean).map_err(|_| "invalid exact_pv PTX")?;
    let canonical = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let expected = include_str!("../tools/ptxas_tval/exact_pv_subject.sha256").trim();
    if format!("{:x}", Sha256::digest(canonical.as_bytes())) != expected {
        return Err("PTX differs from the proved exact_pv subject (proofs/ExactPvPtxLaunch.v)".into());
    }
    Ok(())
}

fn read(directory: &Path, name: &str) -> Result<Vec<u8>, String> {
    fs::read(directory.join(name)).map_err(|e| format!("cannot read exact_pv {name}: {e}"))
}

fn is_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn check_digest(name: &str, bytes: &[u8], expected: &str) -> Result<(), String> {
    let actual = format!("{:x}", Sha256::digest(bytes));
    if actual != expected {
        return Err(format!("exact_pv {name} SHA-256 mismatch"));
    }
    Ok(())
}

fn parse_receipt(bytes: &[u8]) -> Result<BTreeMap<&str, &str>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "exact_pv receipt is not UTF-8")?;
    let mut fields = BTreeMap::new();
    for line in text.lines() {
        let (key, value) = line
            .split_once('=')
            .ok_or("malformed exact_pv receipt line")?;
        if !KEYS.contains(&key) || fields.insert(key, value).is_some() {
            return Err("unknown or duplicate exact_pv receipt field".into());
        }
    }
    if fields.len() != KEYS.len() {
        return Err("incomplete exact_pv validation receipt".into());
    }
    for (key, expected) in [
        ("format", "y-exact-pv-cubin-v1"),
        ("entry", "exact_pv"),
        ("target", "sm_89"),
        ("optimization", "1"),
        ("validator", "loopval"),
        ("verdict", "VALIDATED"),
    ] {
        if fields[key] != expected {
            return Err(format!(
                "unsupported or unsuccessful exact_pv receipt: {key}"
            ));
        }
    }
    let obligations = fields["obligations"];
    if obligations.starts_with('0')
        || !obligations.bytes().all(|b| b.is_ascii_digit())
        || obligations.parse::<u64>().ok().filter(|&n| n > 0).is_none()
    {
        return Err("exact_pv receipt has no validated obligations".into());
    }
    for key in ["ptx_sha256", "sass_sha256", "cubin_sha256"] {
        if !is_digest(fields[key]) {
            return Err(format!("invalid exact_pv receipt digest: {key}"));
        }
    }
    Ok(fields)
}

fn slice(bytes: &[u8], offset: u64, size: u64) -> Result<&[u8], String> {
    let start = usize::try_from(offset).map_err(|_| "cubin offset exceeds host range")?;
    let end = offset.checked_add(size).ok_or("cubin extent overflow")?;
    let end = usize::try_from(end).map_err(|_| "cubin extent exceeds host range")?;
    bytes
        .get(start..end)
        .ok_or_else(|| "truncated exact_pv cubin".into())
}

fn u16_at(bytes: &[u8], offset: u64) -> Result<u16, String> {
    Ok(u16::from_le_bytes(
        slice(bytes, offset, 2)?.try_into().unwrap(),
    ))
}
fn u32_at(bytes: &[u8], offset: u64) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        slice(bytes, offset, 4)?.try_into().unwrap(),
    ))
}
fn u64_at(bytes: &[u8], offset: u64) -> Result<u64, String> {
    Ok(u64::from_le_bytes(
        slice(bytes, offset, 8)?.try_into().unwrap(),
    ))
}

/// Restrict identification to the CUDA ELF64 format and sm_89 target actually
/// validated here. Unknown encodings fail closed; this is not a general ELF
/// parser. The driver remains responsible for loading a structurally valid ELF.
fn identify_cubin(bytes: &[u8]) -> Result<(), String> {
    if slice(bytes, 0, 7)? != b"\x7fELF\x02\x01\x01"
        || slice(bytes, 7, 2)? != [0x41, 8]
        || u16_at(bytes, 16)? != 2
        || u16_at(bytes, 18)? != 190
        || u32_at(bytes, 20)? != 1
        || u16_at(bytes, 52)? != 64
    {
        return Err("exact_pv artifact is not a CUDA ELF64 executable".into());
    }
    // ptxas sm_89 ELF flags: CUDA encoding version 6, SM 89, 64-bit ABI.
    // Reject future/unknown encodings instead of guessing the target.
    if u32_at(bytes, 48)? != 0x0600_5904 {
        return Err("exact_pv cubin target/flags are not the validated sm_89 format".into());
    }
    let program_count = u16_at(bytes, 56)? as u64;
    if program_count != 0 {
        if u16_at(bytes, 54)? != 56 {
            return Err("cannot identify cubin program headers".into());
        }
        slice(bytes, u64_at(bytes, 32)?, 56 * program_count)?;
    }
    let section_offset = u64_at(bytes, 40)?;
    let section_size = u16_at(bytes, 58)? as u64;
    let section_count = u16_at(bytes, 60)? as u64;
    let string_index = u16_at(bytes, 62)? as u64;
    if section_size != 64
        || section_count == 0
        || string_index == 0
        || string_index >= section_count
    {
        return Err("cannot identify exact_pv cubin sections".into());
    }
    slice(bytes, section_offset, section_size * section_count)?;
    let strings_header = section_offset + string_index * section_size;
    if u32_at(bytes, strings_header + 4)? != 3 {
        return Err("cubin section names are not a string table".into());
    }
    let strings = slice(
        bytes,
        u64_at(bytes, strings_header + 24)?,
        u64_at(bytes, strings_header + 32)?,
    )?;
    let mut found = 0;
    for i in 0..section_count {
        let header = section_offset + i * section_size;
        let name_offset = u32_at(bytes, header)? as usize;
        let name_bytes = strings
            .get(name_offset..)
            .ok_or("cubin section name out of bounds")?;
        let name_end = name_bytes
            .iter()
            .position(|&b| b == 0)
            .ok_or("unterminated cubin section name")?;
        if name_bytes[..name_end].starts_with(b".text.")
            && &name_bytes[..name_end] != b".text.exact_pv"
        {
            return Err("cubin contains an unvalidated text entry".into());
        }
        if &name_bytes[..name_end] == b".text.exact_pv" {
            let flags = u64_at(bytes, header + 8)?;
            let size = u64_at(bytes, header + 32)?;
            if u32_at(bytes, header + 4)? != 1 || flags & 6 != 6 || size == 0 {
                return Err("exact_pv ELF section is not executable code".into());
            }
            slice(bytes, u64_at(bytes, header + 24)?, size)?;
            found += 1;
        }
    }
    if found != 1 {
        return Err("cubin must identify exactly one .text.exact_pv entry".into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(crate) struct Bundle {
        pub directory: PathBuf,
        pub cubin: Vec<u8>,
    }

    impl Bundle {
        pub(crate) fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "y-exact-pv-artifact-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            fs::create_dir(&directory).unwrap();
            // A minimal ELF fixture for artifact identification, not GPU code.
            let names = b"\0.shstrtab\0.text.exact_pv\0";
            let text_offset = 64 + 3 * 64 + names.len();
            let mut cubin = vec![0; text_offset + 16];
            cubin[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x41\x08");
            cubin[16..18].copy_from_slice(&2u16.to_le_bytes());
            cubin[18..20].copy_from_slice(&190u16.to_le_bytes());
            cubin[20..24].copy_from_slice(&1u32.to_le_bytes());
            cubin[40..48].copy_from_slice(&64u64.to_le_bytes());
            cubin[48..52].copy_from_slice(&0x0600_5904u32.to_le_bytes());
            cubin[52..54].copy_from_slice(&64u16.to_le_bytes());
            cubin[58..60].copy_from_slice(&64u16.to_le_bytes());
            cubin[60..62].copy_from_slice(&3u16.to_le_bytes());
            cubin[62..64].copy_from_slice(&1u16.to_le_bytes());
            let strings = 128;
            cubin[strings..strings + 4].copy_from_slice(&1u32.to_le_bytes());
            cubin[strings + 4..strings + 8].copy_from_slice(&3u32.to_le_bytes());
            cubin[strings + 24..strings + 32].copy_from_slice(&256u64.to_le_bytes());
            cubin[strings + 32..strings + 40].copy_from_slice(&(names.len() as u64).to_le_bytes());
            let text = 192;
            cubin[text..text + 4].copy_from_slice(&11u32.to_le_bytes());
            cubin[text + 4..text + 8].copy_from_slice(&1u32.to_le_bytes());
            cubin[text + 8..text + 16].copy_from_slice(&6u64.to_le_bytes());
            cubin[text + 24..text + 32].copy_from_slice(&(text_offset as u64).to_le_bytes());
            cubin[text + 32..text + 40].copy_from_slice(&16u64.to_le_bytes());
            cubin[256..text_offset].copy_from_slice(names);
            fs::write(
                directory.join("exact_pv.ptx"),
                include_bytes!("../tests/exact_pv.ptx"),
            )
            .unwrap();
            fs::write(directory.join("exact_pv.sass"), b"fixture SASS").unwrap();
            fs::write(directory.join("exact_pv.cubin"), &cubin).unwrap();
            let bundle = Self { directory, cubin };
            bundle.write_receipt("VALIDATED");
            bundle
        }

        pub(crate) fn write_receipt(&self, verdict: &str) {
            let mut receipt = format!(
                "format=y-exact-pv-cubin-v1\nentry=exact_pv\ntarget=sm_89\noptimization=1\nvalidator=loopval\nverdict={verdict}\nobligations=14\n"
            );
            for extension in ["ptx", "sass", "cubin"] {
                let bytes = fs::read(self.directory.join(format!("exact_pv.{extension}"))).unwrap();
                receipt.push_str(&format!("{extension}_sha256={:x}\n", Sha256::digest(bytes)));
            }
            fs::write(self.directory.join(RECEIPT), receipt).unwrap();
        }

        pub(crate) fn open(&self) -> ValidatedExactPv {
            ValidatedExactPv::open(&self.directory, None).unwrap()
        }
    }

    impl Drop for Bundle {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.directory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_support::Bundle;

    /// `proofs/ExactPvPtxLaunch.v`'s `contract` and `args_of`, as this test
    /// reads them. The Coq file has to say exactly this, or the comparison
    /// below is with something else.
    const CONTRACT: &str = "\
Record contract (L : launch) : Prop := {
  shape_ok : ExactPvLaunchContract.checked_shape (B L) (Q L) (T L) (D L);
  P_aligned : P_ptr L mod 4 = 0;
  Out_aligned : Out_ptr L mod 8 = 0;
  P_fits : 0 <= P_ptr L /\\ P_ptr L + 4 * (B L * Q L * T L) <= two64;
  V_fits : 0 <= V_ptr L /\\ V_ptr L + B L * T L * D L <= two64;
  Out_fits : 0 <= Out_ptr L /\\ Out_ptr L + 8 * (B L * Q L * D L) <= two64;
  P_there : there (before L) (P_ptr L) (4 * (B L * Q L * T L));
  V_there : there (before L) (V_ptr L) (B L * T L * D L);
  Out_there : there (before L) (Out_ptr L) (8 * (B L * Q L * D L));
  Out_apart_P : apart (Out_ptr L) (8 * (B L * Q L * D L)) (P_ptr L) (4 * (B L * Q L * T L));
  Out_apart_V : apart (Out_ptr L) (8 * (B L * Q L * D L)) (V_ptr L) (B L * T L * D L);
  bytes : holds_bytes (before L)
}.";
    const SHAPE: &str = "\
Definition checked_shape (B Q T D : Z) : Prop :=
  1 <= B /\\ 1 <= Q /\\ 1 <= T /\\ 1 <= D /\\
  B * Q * T <= MC.I32MAX /\\
  B * T * D <= MC.I32MAX /\\
  B * Q * D <= MC.I32MAX /\\
  T * (EP.PMAX * EP.VABS) <= EP.I64MAX.";
    /// What a launch passes, in the order the driver matches to the kernel's
    /// parameters.
    const PASSED: &str = "\
Definition passed (L : launch) : list Z :=
  [P_ptr L; V_ptr L; Out_ptr L; T L; D L; Q L;
   B L * Q L * T L; B L * T L * D L; B L * Q L * D L].";
    const FIELDS: [&str; 11] = [
        "shape_ok", "P_aligned", "Out_aligned", "P_fits", "V_fits", "Out_fits",
        "P_there", "V_there", "Out_there", "Out_apart_P", "Out_apart_V",
    ];

    /// The fields of `contract` for these numbers, in `FIELDS`' order. (`bytes`
    /// says memory holds bytes; nothing a launcher could check.) A buffer is
    /// "there" when its allocation holds at least the extent.
    fn contract(dims: [i64; 4], buffers: [(u64, usize); 3]) -> [bool; 11] {
        // Saturating: the products of four i64 do not fit i128, and a
        // saturated one is above every limit here.
        let m = |xs: &[i128]| xs.iter().fold(1i128, |a, &x| a.saturating_mul(x));
        let [b, q, t, d] = dims.map(i128::from);
        let [(p, p_len), (v, v_len), (o, o_len)] = buffers.map(|(a, n)| (a as i128, n as i128));
        let (i32max, two64) = (i32::MAX as i128, 1i128 << 64);
        let (pb, vb, ob) = (m(&[4, b, q, t]), m(&[b, t, d]), m(&[8, b, q, d]));
        let apart = |a: i128, n: i128, a2: i128, n2: i128| {
            a.saturating_add(n) <= a2 || a2.saturating_add(n2) <= a
        };
        [
            [b, q, t, d].iter().all(|&x| 1 <= x)
                && m(&[b, q, t]) <= i32max
                && m(&[b, t, d]) <= i32max
                && m(&[b, q, d]) <= i32max
                && m(&[t, u32::MAX as i128, 128]) <= i64::MAX as i128,
            p % 4 == 0,
            o % 8 == 0,
            p.saturating_add(pb) <= two64,
            v.saturating_add(vb) <= two64,
            o.saturating_add(ob) <= two64,
            pb <= p_len,
            vb <= v_len,
            ob <= o_len,
            apart(o, ob, p, pb),
            apart(o, ob, v, vb),
        ]
    }

    /// The launcher's checks against the contract the theorem assumes: what
    /// passes meets the contract, and what is refused breaks it, apart from the
    /// two things the launcher is stricter about (a null pointer, and a buffer
    /// that ends at exactly 2^64).
    #[test]
    fn the_launcher_accepts_what_the_coq_contract_allows() {
        let launch = include_str!("../proofs/ExactPvPtxLaunch.v");
        let shape = include_str!("../proofs/ExactPvLaunchContract.v");
        for (name, text, wanted) in [
            ("contract", launch, CONTRACT),
            ("passed", launch, PASSED),
            ("checked_shape", shape, SHAPE),
        ] {
            assert!(text.contains(wanted), "the proof's `{name}` is not what this test compares with");
        }
        // splitmix64
        let mut state = 0x2026_1222u64;
        let mut pick = |n: usize| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % n as u64) as usize
        };
        const SMALL: [i64; 6] = [1, 2, 3, 4, 8, 64];
        const EDGE: [i64; 10] = [
            -1, 0, 46_340, 46_341, 65_536, 16_777_216, 16_777_217,
            i32::MAX as i64, i32::MAX as i64 + 1, i64::MAX,
        ];
        let (mut accepted, mut stricter) = (0usize, 0usize);
        let mut only = [0usize; 11];
        for _ in 0..400_000 {
            let mut dims = [0i64; 4];
            for x in &mut dims {
                *x = if pick(8) == 0 { EDGE[pick(EDGE.len())] } else { SMALL[pick(SMALL.len())] };
            }
            let shape = ExactPvShape::new(dims[0], dims[1], dims[2], dims[3]);
            let need = shape.as_ref().map_or([64, 64, 64], |s| s.required_bytes());
            // Each pointer starts at an aligned address, at the top of the
            // address space, or right beside another buffer, then moves a bit.
            let mut at = [0u64; 3];
            let mut buffers = [(0u64, 0usize); 3];
            for (i, n) in need.iter().enumerate() {
                let n = *n as u64;
                let base = match pick(4) {
                    0 => 0u64.wrapping_sub(n),
                    1 if i > 0 => at[pick(i)].wrapping_add(need[pick(3)] as u64),
                    2 if i > 0 => at[pick(i)].wrapping_sub(n),
                    _ => (pick(1 << 20) as u64) << 12,
                };
                at[i] = match pick(4) {
                    0 => base.wrapping_add(pick(9) as u64),
                    1 => base.wrapping_sub(pick(9) as u64),
                    _ => base,
                };
                let len = match pick(12) {
                    0 => n.saturating_sub(1),
                    1 => n + 5,
                    _ => n,
                };
                buffers[i] = (at[i], len as usize);
            }
            let ok = shape.and_then(|s| check_launch_buffers(s, buffers)).is_ok();
            let fields = contract(dims, buffers);
            let meets = fields.iter().all(|&f| f);
            assert!(!ok || meets, "accepted, but breaks the contract: {dims:?} {buffers:?} {fields:?}");
            if meets {
                let ends_at_the_top = |i: usize| at[i] as u128 + need[i] as u128 == 1u128 << 64;
                if (0..3).any(|i| at[i] == 0 || ends_at_the_top(i)) {
                    stricter += 1;
                    assert!(!ok, "a null pointer or a wrapped end was accepted: {buffers:?}");
                } else {
                    assert!(ok, "refused, but meets the contract: {dims:?} {buffers:?}");
                }
            }
            accepted += ok as usize;
            if fields.iter().filter(|&&f| !f).count() == 1 {
                only[fields.iter().position(|&f| !f).unwrap()] += 1;
            }
        }
        assert!(accepted > 10_000, "only {accepted} launches accepted");
        assert!(stricter > 1_000, "only {stricter} at the two stricter edges");
        // Each field was the only thing wrong, often: so each one's check, on
        // its own, is what refused a launch.
        for (field, n) in FIELDS.iter().zip(only) {
            assert!(n > 50, "`{field}` was the only thing wrong in {n} launches");
        }
    }

    /// The launch the checked API makes is the one the theorem is about: the
    /// scalar parameters in `args_of`'s order, the grid `(Q, B)`, `D` threads.
    #[test]
    fn the_launcher_passes_what_the_coq_launch_says() {
        let s = ExactPvShape::new(2, 3, 5, 7).unwrap();
        let (b, q, t, d) = (2, 3, 5, 7);
        assert_eq!(s.scalar_parameters(), [t, d, q, b * q * t, b * t * d, b * q * d]);
        assert_eq!(s.grid(), (q as u32, b as u32, 1));
        assert_eq!(s.block(), (d as u32, 1, 1));
        let launch = include_str!("../proofs/ExactPvPtxLaunch.v");
        assert!(launch.contains(
            "  mk_thread ((Z.of_nat i / D L) mod Q L) (Z.of_nat i / D L / Q L) (Z.of_nat i mod D L)."
        ));
    }

    #[test]
    fn verified_exact_pv_checks_and_pins_all_artifacts() {
        let bundle = Bundle::new();
        let artifact = bundle.open();
        assert_eq!(artifact.checked_cubin().unwrap(), bundle.cubin);
        assert_eq!(
            artifact.cubin_sha256(),
            format!("{:x}", Sha256::digest(&bundle.cubin))
        );
        let expected = format!(
            "{:x}",
            Sha256::digest(include_bytes!("../tests/exact_pv.ptx"))
        );
        ValidatedExactPv::open(&bundle.directory, Some(&expected)).unwrap();
        assert!(ValidatedExactPv::open(&bundle.directory, Some(&"0".repeat(64))).is_err());
        for extension in ["ptx", "sass", "cubin"] {
            let path = bundle.directory.join(format!("exact_pv.{extension}"));
            let original = fs::read(&path).unwrap();
            let mut changed = original.clone();
            let last = changed.len() - 1;
            changed[last] ^= 1;
            fs::write(&path, changed).unwrap();
            assert!(
                artifact.checked_cubin().is_err(),
                "changed {extension} accepted"
            );
            assert!(ValidatedExactPv::open(&bundle.directory, None).is_err());
            fs::write(&path, original).unwrap();
        }
        // Rewriting the receipt along with a replaced cubin cannot repin an
        // already-open artifact.
        let mut changed = bundle.cubin.clone();
        *changed.last_mut().unwrap() ^= 1;
        fs::write(bundle.directory.join("exact_pv.cubin"), changed).unwrap();
        bundle.write_receipt("VALIDATED");
        assert!(artifact
            .checked_cubin()
            .unwrap_err()
            .contains("receipt changed"));
    }

    #[test]
    fn verified_exact_pv_fails_closed_for_receipts_and_missing_artifacts() {
        let bundle = Bundle::new();
        let good = fs::read_to_string(bundle.directory.join(RECEIPT)).unwrap();
        for receipt in [
            good.replace("verdict=VALIDATED", "verdict=REFUSED"),
            good.replace("obligations=14", "obligations=0"),
            good.replace("obligations=14", "obligations=+14"),
            good.replace("target=sm_89", "target=sm_90"),
            good.replace("entry=exact_pv\n", ""),
            format!("{good}entry=exact_pv\n"),
            format!("{good}unidentified=1\n"),
        ] {
            fs::write(bundle.directory.join(RECEIPT), receipt).unwrap();
            assert!(ValidatedExactPv::open(&bundle.directory, None).is_err());
        }
        fs::write(bundle.directory.join(RECEIPT), &good).unwrap();
        let artifact = bundle.open();
        for file in [RECEIPT, "exact_pv.ptx", "exact_pv.sass", "exact_pv.cubin"] {
            let path = bundle.directory.join(file);
            let saved = fs::read(&path).unwrap();
            fs::remove_file(&path).unwrap();
            assert!(artifact.checked_cubin().is_err());
            assert!(ValidatedExactPv::open(&bundle.directory, None).is_err());
            fs::write(&path, saved).unwrap();
        }
    }

    #[test]
    fn verified_exact_pv_rejects_wrong_index_even_with_a_fresh_valid_receipt() {
        let bundle = Bundle::new();
        let subject = include_str!("../tests/exact_pv.ptx");
        let altered = subject.replacen("add.s32 %r17, %r11, %r14;", "mov.u32 %r17, %r11;", 1);
        assert_ne!(altered, subject, "index anchor moved");
        fs::write(bundle.directory.join("exact_pv.ptx"), altered).unwrap();
        bundle.write_receipt("VALIDATED");
        assert!(ValidatedExactPv::open(&bundle.directory, None)
            .unwrap_err()
            .contains("PTX differs from the proved exact_pv subject"));
    }

    #[test]
    fn verified_exact_pv_subject_identity_ignores_comments_and_whitespace() {
        let subject = include_str!("../tests/exact_pv.ptx");
        let annotated = format!(
            "/* comments only */\n{}",
            subject.replace(
                "    add.s32 %r17, %r11, %r14;",
                "\tadd.s32  %r17, %r11, %r14; // index\n"
            )
        );
        require_proved_subject(annotated.as_bytes()).unwrap();
        assert!(require_proved_subject(format!("{subject}/* unterminated").as_bytes()).is_err());
    }

    #[test]
    fn verified_exact_pv_rejects_unidentified_or_incompatible_elf() {
        let bundle = Bundle::new();
        for index in [
            0, 4, 5, 7, 8, 16, 18, 20, 48, 49, 51, 52, 58, 60, 62, 192, 196,
        ] {
            let mut changed = bundle.cubin.clone();
            changed[index] ^= 1;
            fs::write(bundle.directory.join("exact_pv.cubin"), changed).unwrap();
            bundle.write_receipt("VALIDATED");
            assert!(
                ValidatedExactPv::open(&bundle.directory, None).is_err(),
                "accepted ELF mutation at {index}"
            );
        }
        let mut changed = bundle.cubin.clone();
        changed[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(identify_cubin(&changed).is_err());
        for length in 0..bundle.cubin.len() {
            assert!(identify_cubin(&bundle.cubin[..length]).is_err());
        }
    }
}
