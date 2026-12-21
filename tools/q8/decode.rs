//! Standalone no-dependency decoder for the Nerial LQ8W-v1 storage format.
//! rustc --edition 2021 -O decode.rs -o nerial-q8-unpack
//! nerial-q8-unpack weights.q8 weights.bin
//! Structural validation here; use codec.py unpack to also verify both manifest hashes.
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"LQ8W\0\x01\r\n";
const MAX_FLOATS: usize = 2_000_000;
const MAX_TENSORS: usize = 512;
const MAX_FILE: u64 = (MAX_FLOATS * 8 + 16 + 12 * MAX_TENSORS) as u64;

fn next<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
    if n > input.len() { return Err("truncated weight payload"); }
    let (a,b) = input.split_at(n);
    *input = b;
    Ok(a)
}

fn u32_of(v: &[u8]) -> usize {
    u32::from_le_bytes(v.try_into().expect("checked format field width")) as usize
}

pub fn decode(bytes: &[u8]) -> Result<Vec<u8>, &'static str> {
    if bytes.len() as u64 > MAX_FILE { return Err("weight payload exceeds limit"); }
    let mut input = bytes;
    let h = next(&mut input,16)?;
    if &h[..8] != MAGIC { return Err("unsupported weight magic/version"); }
    let count = u32_of(&h[8..12]);
    let tensors = u32_of(&h[12..16]);
    if count==0 || count>MAX_FLOATS || tensors==0 || tensors>MAX_TENSORS {
        return Err("unsupported weight sizes");
    }
    let mut out = Vec::with_capacity(count*4);
    let mut remaining = count;
    for _ in 0..tensors {
        let rec = next(&mut input,12)?;
        let tag = rec[0];
        let r = u32_of(&rec[4..8]);
        let c = u32_of(&rec[8..12]);
        let n = r.checked_mul(c).ok_or("integer overflow in tensor shape")?;
        if rec[1..4] != [0;3] || n==0 || n>remaining { return Err("invalid tensor record"); }
        remaining-=n;
        if tag==0 {
            let raw = next(&mut input,4*n)?;
            if raw.chunks_exact(4).any(|p| !f32::from_le_bytes(p.try_into().unwrap()).is_finite()) {
                return Err("non-finite uncompressed tensor");
            }
            out.extend_from_slice(raw);
        } else if tag==1 {
            for _ in 0..r {
                let v = next(&mut input,4+c)?;
                let scale = f32::from_le_bytes(v[..4].try_into().unwrap());
                if !scale.is_finite() || scale.is_sign_negative() { return Err("invalid Q8 scale"); }
                for &q in &v[4..] {
                    let k = q as i8;
                    if k == -128 || (scale==0. && k!=0) { return Err("invalid Q8 code"); }
                    let f = scale * k as f32;
                    if !f.is_finite() { return Err("non-finite quantized tensor"); }
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
        } else {
            return Err("unknown tensor codec");
        }
    }
    if remaining!=0 || !input.is_empty() { return Err("invalid totals or trailing bytes"); }
    Ok(out)
}

fn run() -> Result<(),Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().collect();
    if a.len()!=3 {
        return Err("usage: nerial-q8-unpack INPUT.q8 OUTPUT.bin (must not exist)".into());
    }
    let mut payload = Vec::new();
    std::fs::File::open(&a[1])?.take(MAX_FILE+1).read_to_end(&mut payload)?;
    let q = decode(&payload)?;
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&a[2])?;
    f.write_all(&q)?;
    f.sync_all()?;
    println!("Decoded {} bytes of float32 weights",q.len());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Decode failed: {e}");
        std::process::exit(1)
    }
}
