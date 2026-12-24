// The library's text functions (text.ysu) against Rust's own `{}`.
// usage: text 32 FROM TO     every F32 whose bits lie in FROM..TO
//        text 64 SECONDS SEED     F64 values made up from SEED
use std::io::Write;
extern "C" {
    fn lib_text64(t: *mut u64, x: u64) -> u64;
    fn lib_text32(t: *mut u64, x: u32) -> u64;
}
struct Buf {
    b: [u8; 512],
    n: usize,
}
impl Write for Buf {
    fn write(&mut self, s: &[u8]) -> std::io::Result<usize> {
        self.b[self.n..self.n + s.len()].copy_from_slice(s);
        self.n += s.len();
        Ok(s.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
/// Same length, same characters, and nothing after them in the 384 bytes.
fn check(t: &[u64; 48], n: u64, want: std::fmt::Arguments, bad: &mut u64, longest: &mut usize) {
    let mut w = Buf { b: [0; 512], n: 0 };
    w.write_fmt(want).unwrap();
    *longest = (*longest).max(w.n);
    let got = unsafe { std::slice::from_raw_parts(t.as_ptr() as *const u8, 384) };
    if n as usize != w.n || got[..w.n] != w.b[..w.n] || got[w.n..].iter().any(|c| *c != 0) {
        *bad += 1;
        if *bad < 5 {
            println!("BAD: Rust {}, Y {}", String::from_utf8_lossy(&w.b[..w.n]), String::from_utf8_lossy(got).trim_end_matches('\0'));
        }
    }
}
fn made_up(s: &mut u64) -> u64 {
    let (r, q) = (next(s), next(s));
    let near = |bits: u64| (bits as i64 + ((q >> 32) % 5) as i64 - 2).max(0) as u64;
    let x = match r % 8 {
        0 | 1 => q,
        // few digits
        2 => {
            let (m, e) = (q % 10u64.pow(1 + (r >> 8) as u32 % 17), ((r >> 32) % 640) as i64 - 330);
            format!("{m}e{e}").parse::<f64>().unwrap().to_bits()
        }
        // powers of two, powers of ten, and their neighbours
        3 => near((q % 2047) << 52),
        4 => near(format!("1e{}", (q % 633) as i64 - 324).parse::<f64>().unwrap().to_bits()),
        // subnormal
        5 => (q >> 12) >> ((r >> 8) % 52),
        // whole numbers, halves, quarters
        6 => ((q >> ((r >> 8) % 64)) as f64 / [1.0, 2.0, 4.0, 1024.0][(r >> 16) as usize % 4]).to_bits(),
        // few bits set
        _ => ((q % 2047) << 52) | (((q >> 11) & 0xfff) << ((r >> 8) % 41)),
    };
    x ^ ((r >> 7) << 63)
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mut bad, mut n, mut longest) = (0u64, 0u64, 0usize);
    let start = std::time::Instant::now();
    if a[1] == "32" {
        for x in a[2].parse::<u64>().unwrap()..a[3].parse::<u64>().unwrap() {
            let mut t = [0u64; 48];
            let got = unsafe { lib_text32(t.as_mut_ptr(), x as u32) };
            check(&t, got, format_args!("{}", f32::from_bits(x as u32)), &mut bad, &mut longest);
            n += 1;
        }
    } else {
        let (seconds, mut s) = (a[2].parse::<f64>().unwrap(), a[3].parse::<u64>().unwrap() * 1000003);
        while n % 1000 != 0 || start.elapsed().as_secs_f64() < seconds {
            let x = made_up(&mut s);
            let mut t = [0u64; 48];
            let got = unsafe { lib_text64(t.as_mut_ptr(), x) };
            check(&t, got, format_args!("{}", f64::from_bits(x)), &mut bad, &mut longest);
            n += 1;
        }
    }
    println!("text {} {}: {n} values, {bad} wrong, longest text {longest}", a[1], a[2..].join(" "));
}
