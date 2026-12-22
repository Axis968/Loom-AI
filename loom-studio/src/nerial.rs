//! Native, CPU-only inference for the trained Nérial Dialogue B checkpoint.
//! Uses its actual 164,077 f32 parameters and local dynamic-copy vocabulary.
//! No filesystem, web, Python, assets download, text templates or external inference.
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const D: usize = 64;
const H: usize = 4;
const HD: usize = D / H;
const FF: usize = 192;
const CONTEXT: usize = 128;
const VOCAB: usize = 173;
const WIDTH: usize = VOCAB + 64;
const PARAMS: usize = 164077;
pub const CHECKPOINT: &str = "aa4d8339314073c618801c9299b84dd241d3ee9f6d257055b2f3ba95da24da76";
type Vec64 = [f32; D];

#[derive(Deserialize)]
struct Descriptor {
    name: String,
    shape: Vec<usize>,
    offset: usize,
    count: usize,
}
#[derive(Deserialize)]
struct Manifest {
    schema: u32,
    vocab: Vec<String>,
    tensors: Vec<Descriptor>,
    source_sha256: String,
}
type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;
fn take(t: &mut Tensors, key: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let (given, data) = t
        .remove(key)
        .ok_or_else(|| format!("Tenseur absent : {key}"))?;
    if given != shape {
        return Err(format!("Dimensions inattendues : {key}"));
    }
    Ok(data)
}
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
}
impl Linear {
    fn new(t: &mut Tensors, path: &str, cols: usize, rows: usize) -> Result<Self, String> {
        Ok(Self {
            w: take(t, &format!("{path}.weight"), &[rows, cols])?,
            b: take(t, &format!("{path}.bias"), &[rows])?,
        })
    }
    fn apply<const IN: usize, const OUT: usize>(&self, x: &[f32; IN]) -> [f32; OUT] {
        let mut y = [0.; OUT];
        for ((o, w), b) in y.iter_mut().zip(self.w.chunks_exact(IN)).zip(&self.b) {
            *o = dot(w, x) + b;
        }
        y
    }
}
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Four independent accumulators allow SIMD without CPU-specific instructions.
    let mut v = [0.; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for i in 0..4 {
            v[i] += x[i] * y[i]
        }
    }
    (v[0] + v[1]) + (v[2] + v[3])
}
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}
impl Norm {
    fn new(t: &mut Tensors, p: &str) -> Result<Self, String> {
        Ok(Self {
            w: take(t, &format!("{p}.weight"), &[D])?,
            b: take(t, &format!("{p}.bias"), &[D])?,
        })
    }
    fn apply(&self, x: &Vec64) -> Vec64 {
        let m = x.iter().sum::<f32>() / (D as f32);
        let var = x.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / (D as f32);
        let scale = (var + 1e-5).sqrt().recip();
        std::array::from_fn(|i| (x[i] - m) * scale * self.w[i] + self.b[i])
    }
}
// Nérial was trained with Pytorch's exact erf-mode GELU, not the tanh-mode GELU.
// Abramowitz & Stegun 7.1.26: erf approx. maximum absolute error 1.5e-7.
#[inline]
fn gelu(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let t = (1. + 0.3275911 * z.abs()).recip();
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf = (1. - poly * (-z * z).exp()).copysign(z);
    0.5 * x * (1. + erf)
}
struct Block {
    ln: Norm,
    qkv: Linear,
    out: Linear,
    ffn: Norm,
    up: Linear,
    down: Linear,
}
#[derive(Default)]
struct LayerCache {
    k: Vec<Vec64>,
    v: Vec<Vec64>,
}
impl Block {
    fn new(t: &mut Tensors, i: usize) -> Result<Self, String> {
        let p = format!("blocks.{i}");
        Ok(Self {
            ln: Norm::new(t, &format!("{p}.norm"))?,
            qkv: Linear::new(t, &format!("{p}.qkv"), D, 3 * D)?,
            out: Linear::new(t, &format!("{p}.out"), D, D)?,
            ffn: Norm::new(t, &format!("{p}.ff.0"))?,
            up: Linear::new(t, &format!("{p}.ff.1"), D, FF)?,
            down: Linear::new(t, &format!("{p}.ff.3"), FF, D)?,
        })
    }
    fn step(&self, x: Vec64, cache: &mut LayerCache) -> Vec64 {
        let qkv = self.qkv.apply::<D, FF>(&self.ln.apply(&x));
        cache.k.push(std::array::from_fn(|i| qkv[D + i]));
        cache.v.push(std::array::from_fn(|i| qkv[2 * D + i]));
        let n = cache.k.len();
        let mut context = [0.; D];
        let mut s = [0.; CONTEXT];
        for head in 0..H {
            let lo = head * HD;
            let hi = lo + HD;
            let q = &qkv[lo..hi];
            let mut max = f32::NEG_INFINITY;
            for (p, k) in s[..n].iter_mut().zip(&cache.k) {
                *p = dot(q, &k[lo..hi]) * 0.25;
                max = max.max(*p)
            }
            let mut denom = 0.;
            for p in &mut s[..n] {
                *p = (*p - max).exp();
                denom += *p
            }
            for (&w, v) in s[..n].iter().zip(&cache.v) {
                let w = w / denom;
                for i in lo..hi {
                    context[i] += w * v[i]
                }
            }
        }
        let out: Vec64 = self.out.apply(&context);
        let y = std::array::from_fn(|i| x[i] + out[i]);
        let mut up = self.up.apply::<D, FF>(&self.ffn.apply(&y));
        for a in &mut up {
            *a = gelu(*a)
        }
        let ff = self.down.apply::<FF, D>(&up);
        std::array::from_fn(|i| y[i] + ff[i])
    }
}
pub struct Engine {
    vocab: Vec<String>,
    lookup: HashMap<String, usize>,
    emb: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    final_norm: Norm,
    head: Linear,
}
#[derive(Debug)]
pub struct Generation {
    pub text: String,
    /// Original greedy output IDs, including EOS (4) if emitted.
    pub ids: Vec<usize>,
    /// Counts text tokens, not the end marker.
    pub generated_tokens: usize,
    pub stop_reason: &'static str,
    pub context_truncated: bool,
    pub first_token_ms: Option<f64>,
    pub duration_ms: f64,
    pub tokens_per_second: f64,
}
impl Engine {
    pub fn load(meta_json: &[u8], fp32: &[u8]) -> Result<Self, String> {
        if meta_json.len() > 128 * 1024 || fp32.len() != PARAMS * 4 {
            return Err("Taille du modèle Nérial incorrecte.".into());
        }
        let m: Manifest = serde_json::from_slice(meta_json)
            .map_err(|e| format!("Manifeste Nérial illisible : {e}"))?;
        if m.schema != 1
            || m.source_sha256 != CHECKPOINT
            || m.tensors.len() != 42
            || m.vocab.len() != VOCAB
            || m.vocab.iter().collect::<HashSet<_>>().len() != VOCAB
            || m.vocab[..5] != ["<pad>", "<user>", "<assistant>", "<unk>", "<end>"]
        {
            return Err("Ce modèle n'est pas Nérial Dialogue B.".into());
        }
        let mut tensors = Tensors::new();
        let mut end = 0;
        for d in m.tensors {
            let count = d
                .shape
                .iter()
                .try_fold(1usize, |x, &y| x.checked_mul(y))
                .ok_or("Dimensions excessives")?;
            if count != d.count || d.offset != end || d.count > PARAMS - end || count == 0 {
                return Err("Index du modèle invalide.".into());
            }
            end += d.count;
            let data = fp32[d.offset * 4..end * 4]
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                .collect::<Vec<_>>();
            if data.iter().any(|a| !a.is_finite())
                || tensors.insert(d.name, (d.shape, data)).is_some()
            {
                return Err("Tenseur Nérial invalide.".into());
            }
        }
        if end != PARAMS {
            return Err("Modèle Nérial incomplet.".into());
        }
        let lookup = m
            .vocab
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i))
            .collect();
        let emb = take(&mut tensors, "emb.weight", &[WIDTH, D])?;
        let pos = take(&mut tensors, "pos", &[1, CONTEXT, D])?;
        let blocks = (0..3)
            .map(|i| Block::new(&mut tensors, i))
            .collect::<Result<Vec<_>, _>>()?;
        let final_norm = Norm::new(&mut tensors, "blocks.3")?;
        let head = Linear::new(&mut tensors, "head", D, WIDTH)?;
        if !tensors.is_empty() {
            return Err("Poids inattendus.".into());
        }
        Ok(Self {
            vocab: m.vocab,
            lookup,
            emb,
            pos,
            blocks,
            final_norm,
            head,
        })
    }
    fn step(&self, token: usize, pos: usize, c: &mut [LayerCache; 3]) -> Vec64 {
        let mut x = std::array::from_fn(|i| self.emb[token * D + i] + self.pos[pos * D + i]);
        for (block, cache) in self.blocks.iter().zip(c.iter_mut()) {
            x = block.step(x, cache)
        }
        x
    }
    fn prefill(&self, context: &[usize], c: &mut [LayerCache; 3]) -> Vec64 {
        for b in &mut *c {
            b.k.clear();
            b.v.clear()
        }
        let mut x = [0.; D];
        for (pos, &tok) in context.iter().enumerate() {
            x = self.step(tok, pos, c)
        }
        x
    }
    fn encode(&self, history: &[String]) -> (Vec<usize>, Vec<String>) {
        let mut ids = Vec::new();
        let mut dynamic = Vec::<String>::new();
        for (i, s) in history.iter().enumerate() {
            ids.push(1 + i % 2);
            for w in split(s) {
                let id = if let Some(&v) = self.lookup.get(w) {
                    v
                } else if let Some(ix) = dynamic.iter().position(|a| a == w) {
                    VOCAB + ix
                } else if dynamic.len() < 64 {
                    dynamic.push(w.to_owned());
                    VOCAB + dynamic.len() - 1
                } else {
                    3
                };
                ids.push(id)
            }
        }
        ids.push(2);
        (ids, dynamic)
    }
    /// Consumes ordered ("user" / "assistant", message) turns. IDs include EOS.
    pub fn generate(&self, history: &[(&str, &str)], budget: usize) -> Result<Generation, String> {
        self.generate_with(history, budget, |_| true)
    }
    /// Synchronously emits measured generation, one decoded text delta per token.
    /// Returning false from on_delta stops the request before the next forward pass.
    pub fn generate_with<F: FnMut(&str) -> bool>(
        &self,
        history: &[(&str, &str)],
        budget: usize,
        on_delta: F,
    ) -> Result<Generation, String> {
        self.generate_native(&prepare(history)?, budget, on_delta)
    }
    /// Mirrors the training-side decoder for parity probes, including an empty turn.
    /// The UI should use generate_with, which additionally enforces its chat policy.
    pub fn generate_native<F: FnMut(&str) -> bool>(
        &self,
        turns: &[String],
        budget: usize,
        mut on_delta: F,
    ) -> Result<Generation, String> {
        if budget == 0 {
            return Err("Le budget de génération doit être positif.".into());
        }
        if turns.len() > 64 || turns.iter().any(|s| s.chars().count() > 4096) {
            return Err("Contexte trop long.".into());
        }
        let start = Instant::now();
        let (mut seq, dyn_vocab) = self.encode(turns);
        let mut caches = std::array::from_fn(|_| LayerCache::default());
        let mut x = self.prefill(&seq[seq.len().saturating_sub(CONTEXT)..], &mut caches);
        let mut ids = Vec::new();
        let mut tokens = Vec::new();
        let mut text = String::new();
        let mut first = None;
        let mut reason = "limit";
        let limit = budget.min(128);
        for i in 0..limit {
            let logits = self.head.apply::<D, WIDTH>(&self.final_norm.apply(&x));
            let mut best = 4;
            for j in 5..VOCAB + dyn_vocab.len() {
                if logits[j] > logits[best] {
                    best = j
                }
            }
            if !logits[best].is_finite() {
                return Err("Sortie Nérial non finie.".into());
            }
            ids.push(best);
            if best == 4 {
                reason = "eos";
                break;
            }
            tokens.push(if best < VOCAB {
                self.vocab[best].as_str()
            } else {
                dyn_vocab[best - VOCAB].as_str()
            });
            seq.push(best);
            let next = render(&tokens);
            let delta = next
                .strip_prefix(&text)
                .ok_or("Décodage Nérial incohérent.")?;
            if !delta.is_empty() && first.is_none() {
                first = Some(start.elapsed().as_secs_f64() * 1000.)
            }
            let more = on_delta(delta);
            text = next;
            if !more {
                reason = "cancelled";
                break;
            }
            if i + 1 != limit {
                x = if seq.len() > CONTEXT {
                    self.prefill(&seq[seq.len() - CONTEXT..], &mut caches)
                } else {
                    self.step(best, seq.len() - 1, &mut caches)
                }
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        Ok(Generation {
            text,
            ids,
            generated_tokens: tokens.len(),
            stop_reason: reason,
            context_truncated: seq.len() > CONTEXT,
            first_token_ms: first,
            duration_ms: seconds * 1000.,
            tokens_per_second: tokens.len() as f64 / seconds.max(1e-12),
        })
    }
    /// Unmasked first-step logits for offline parity verification against PyTorch.
    pub fn first_logits(&self, history: &[(&str, &str)]) -> Result<Vec<f32>, String> {
        let (ids, _) = self.encode(&prepare(history)?);
        let mut c = std::array::from_fn(|_| LayerCache::default());
        let h = self.prefill(&ids[ids.len().saturating_sub(CONTEXT)..], &mut c);
        Ok(self
            .head
            .apply::<D, WIDTH>(&self.final_norm.apply(&h))
            .to_vec())
    }
}
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn prepare(history: &[(&str, &str)]) -> Result<Vec<String>, String> {
    if history.is_empty() || history.len() > 64 {
        return Err("Le dialogue doit contenir 1 à 64 messages.".into());
    }
    let mut turns: Vec<(&str, String)> = Vec::new();
    for &(role, raw) in history {
        if role == "system" || role == "developer" {
            continue;
        }
        let s = raw.trim_matches(py_space);
        if !matches!(role, "user" | "assistant") || s.is_empty() || s.chars().count() > 4096 {
            return Err("Message Nérial invalide (1 à 4 096 caractères).".into());
        }
        if let Some((r, prior)) = turns.last_mut() {
            if *r == role {
                prior.push('\n');
                prior.push_str(s);
                let n = prior.chars().count();
                if n > 4096 {
                    let byte = prior.char_indices().nth(n - 4096).unwrap().0;
                    prior.drain(..byte);
                }
                continue;
            }
        }
        turns.push((role, s.to_string()))
    }
    if turns.last().map(|x| x.0) != Some("user") {
        return Err("Le dernier message doit venir de l'utilisateur.".into());
    }
    let start = turns.len().saturating_sub(9);
    let start = start + usize::from(turns[start].0 != "user");
    Ok(turns.into_iter().skip(start).map(|x| x.1).collect())
}
fn split(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in s.char_indices() {
        if word(c) {
            if start.is_none() {
                start = Some(i)
            }
        } else {
            if let Some(a) = start.take() {
                out.push(&s[a..i])
            }
            if !py_space(c) {
                out.push(&s[i..i + c.len_utf8()])
            }
        }
    }
    if let Some(a) = start {
        out.push(&s[a..])
    }
    out
}
fn render(tokens: &[&str]) -> String {
    let mut out = String::new();
    let mut suppress_space = false;
    for &w in tokens {
        if !out.is_empty() && !suppress_space && !matches!(w, "." | "," | "'" | "-") {
            out.push(' ')
        }
        out.push_str(w);
        suppress_space = matches!(w, "'" | "-")
    }
    out
}

// Compact Unicode alphanumeric table for Python re \w (unlike Rust Alphabetic, this excludes combining marks).
// Generated from Python Unicode categories L*, N*, plus U+005F. Unicode version 15.0.0.
fn word(c: char) -> bool {
    let v = c as u32;
    let n = WORD_RANGES.partition_point(|&(_, end)| end < v);
    WORD_RANGES.get(n).map_or(false, |&(begin, _)| begin <= v)
}
const WORD_RANGES: &[(u32, u32)] = &[
    (48, 57),
    (65, 90),
    (95, 95),
    (97, 122),
    (170, 170),
    (178, 179),
    (181, 181),
    (185, 186),
    (188, 190),
    (192, 214),
    (216, 246),
    (248, 705),
    (710, 721),
    (736, 740),
    (748, 748),
    (750, 750),
    (880, 884),
    (886, 887),
    (890, 893),
    (895, 895),
    (902, 902),
    (904, 906),
    (908, 908),
    (910, 929),
    (931, 1013),
    (1015, 1153),
    (1162, 1327),
    (1329, 1366),
    (1369, 1369),
    (1376, 1416),
    (1488, 1514),
    (1519, 1522),
    (1568, 1610),
    (1632, 1641),
    (1646, 1647),
    (1649, 1747),
    (1749, 1749),
    (1765, 1766),
    (1774, 1788),
    (1791, 1791),
    (1808, 1808),
    (1810, 1839),
    (1869, 1957),
    (1969, 1969),
    (1984, 2026),
    (2036, 2037),
    (2042, 2042),
    (2048, 2069),
    (2074, 2074),
    (2084, 2084),
    (2088, 2088),
    (2112, 2136),
    (2144, 2154),
    (2160, 2183),
    (2185, 2190),
    (2208, 2249),
    (2308, 2361),
    (2365, 2365),
    (2384, 2384),
    (2392, 2401),
    (2406, 2415),
    (2417, 2432),
    (2437, 2444),
    (2447, 2448),
    (2451, 2472),
    (2474, 2480),
    (2482, 2482),
    (2486, 2489),
    (2493, 2493),
    (2510, 2510),
    (2524, 2525),
    (2527, 2529),
    (2534, 2545),
    (2548, 2553),
    (2556, 2556),
    (2565, 2570),
    (2575, 2576),
    (2579, 2600),
    (2602, 2608),
    (2610, 2611),
    (2613, 2614),
    (2616, 2617),
    (2649, 2652),
    (2654, 2654),
    (2662, 2671),
    (2674, 2676),
    (2693, 2701),
    (2703, 2705),
    (2707, 2728),
    (2730, 2736),
    (2738, 2739),
    (2741, 2745),
    (2749, 2749),
    (2768, 2768),
    (2784, 2785),
    (2790, 2799),
    (2809, 2809),
    (2821, 2828),
    (2831, 2832),
    (2835, 2856),
    (2858, 2864),
    (2866, 2867),
    (2869, 2873),
    (2877, 2877),
    (2908, 2909),
    (2911, 2913),
    (2918, 2927),
    (2929, 2935),
    (2947, 2947),
    (2949, 2954),
    (2958, 2960),
    (2962, 2965),
    (2969, 2970),
    (2972, 2972),
    (2974, 2975),
    (2979, 2980),
    (2984, 2986),
    (2990, 3001),
    (3024, 3024),
    (3046, 3058),
    (3077, 3084),
    (3086, 3088),
    (3090, 3112),
    (3114, 3129),
    (3133, 3133),
    (3160, 3162),
    (3165, 3165),
    (3168, 3169),
    (3174, 3183),
    (3192, 3198),
    (3200, 3200),
    (3205, 3212),
    (3214, 3216),
    (3218, 3240),
    (3242, 3251),
    (3253, 3257),
    (3261, 3261),
    (3293, 3294),
    (3296, 3297),
    (3302, 3311),
    (3313, 3314),
    (3332, 3340),
    (3342, 3344),
    (3346, 3386),
    (3389, 3389),
    (3406, 3406),
    (3412, 3414),
    (3416, 3425),
    (3430, 3448),
    (3450, 3455),
    (3461, 3478),
    (3482, 3505),
    (3507, 3515),
    (3517, 3517),
    (3520, 3526),
    (3558, 3567),
    (3585, 3632),
    (3634, 3635),
    (3648, 3654),
    (3664, 3673),
    (3713, 3714),
    (3716, 3716),
    (3718, 3722),
    (3724, 3747),
    (3749, 3749),
    (3751, 3760),
    (3762, 3763),
    (3773, 3773),
    (3776, 3780),
    (3782, 3782),
    (3792, 3801),
    (3804, 3807),
    (3840, 3840),
    (3872, 3891),
    (3904, 3911),
    (3913, 3948),
    (3976, 3980),
    (4096, 4138),
    (4159, 4169),
    (4176, 4181),
    (4186, 4189),
    (4193, 4193),
    (4197, 4198),
    (4206, 4208),
    (4213, 4225),
    (4238, 4238),
    (4240, 4249),
    (4256, 4293),
    (4295, 4295),
    (4301, 4301),
    (4304, 4346),
    (4348, 4680),
    (4682, 4685),
    (4688, 4694),
    (4696, 4696),
    (4698, 4701),
    (4704, 4744),
    (4746, 4749),
    (4752, 4784),
    (4786, 4789),
    (4792, 4798),
    (4800, 4800),
    (4802, 4805),
    (4808, 4822),
    (4824, 4880),
    (4882, 4885),
    (4888, 4954),
    (4969, 4988),
    (4992, 5007),
    (5024, 5109),
    (5112, 5117),
    (5121, 5740),
    (5743, 5759),
    (5761, 5786),
    (5792, 5866),
    (5870, 5880),
    (5888, 5905),
    (5919, 5937),
    (5952, 5969),
    (5984, 5996),
    (5998, 6000),
    (6016, 6067),
    (6103, 6103),
    (6108, 6108),
    (6112, 6121),
    (6128, 6137),
    (6160, 6169),
    (6176, 6264),
    (6272, 6276),
    (6279, 6312),
    (6314, 6314),
    (6320, 6389),
    (6400, 6430),
    (6470, 6509),
    (6512, 6516),
    (6528, 6571),
    (6576, 6601),
    (6608, 6618),
    (6656, 6678),
    (6688, 6740),
    (6784, 6793),
    (6800, 6809),
    (6823, 6823),
    (6917, 6963),
    (6981, 6988),
    (6992, 7001),
    (7043, 7072),
    (7086, 7141),
    (7168, 7203),
    (7232, 7241),
    (7245, 7293),
    (7296, 7304),
    (7312, 7354),
    (7357, 7359),
    (7401, 7404),
    (7406, 7411),
    (7413, 7414),
    (7418, 7418),
    (7424, 7615),
    (7680, 7957),
    (7960, 7965),
    (7968, 8005),
    (8008, 8013),
    (8016, 8023),
    (8025, 8025),
    (8027, 8027),
    (8029, 8029),
    (8031, 8061),
    (8064, 8116),
    (8118, 8124),
    (8126, 8126),
    (8130, 8132),
    (8134, 8140),
    (8144, 8147),
    (8150, 8155),
    (8160, 8172),
    (8178, 8180),
    (8182, 8188),
    (8304, 8305),
    (8308, 8313),
    (8319, 8329),
    (8336, 8348),
    (8450, 8450),
    (8455, 8455),
    (8458, 8467),
    (8469, 8469),
    (8473, 8477),
    (8484, 8484),
    (8486, 8486),
    (8488, 8488),
    (8490, 8493),
    (8495, 8505),
    (8508, 8511),
    (8517, 8521),
    (8526, 8526),
    (8528, 8585),
    (9312, 9371),
    (9450, 9471),
    (10102, 10131),
    (11264, 11492),
    (11499, 11502),
    (11506, 11507),
    (11517, 11517),
    (11520, 11557),
    (11559, 11559),
    (11565, 11565),
    (11568, 11623),
    (11631, 11631),
    (11648, 11670),
    (11680, 11686),
    (11688, 11694),
    (11696, 11702),
    (11704, 11710),
    (11712, 11718),
    (11720, 11726),
    (11728, 11734),
    (11736, 11742),
    (11823, 11823),
    (12293, 12295),
    (12321, 12329),
    (12337, 12341),
    (12344, 12348),
    (12353, 12438),
    (12445, 12447),
    (12449, 12538),
    (12540, 12543),
    (12549, 12591),
    (12593, 12686),
    (12690, 12693),
    (12704, 12735),
    (12784, 12799),
    (12832, 12841),
    (12872, 12879),
    (12881, 12895),
    (12928, 12937),
    (12977, 12991),
    (13312, 19903),
    (19968, 42124),
    (42192, 42237),
    (42240, 42508),
    (42512, 42539),
    (42560, 42606),
    (42623, 42653),
    (42656, 42735),
    (42775, 42783),
    (42786, 42888),
    (42891, 42954),
    (42960, 42961),
    (42963, 42963),
    (42965, 42969),
    (42994, 43009),
    (43011, 43013),
    (43015, 43018),
    (43020, 43042),
    (43056, 43061),
    (43072, 43123),
    (43138, 43187),
    (43216, 43225),
    (43250, 43255),
    (43259, 43259),
    (43261, 43262),
    (43264, 43301),
    (43312, 43334),
    (43360, 43388),
    (43396, 43442),
    (43471, 43481),
    (43488, 43492),
    (43494, 43518),
    (43520, 43560),
    (43584, 43586),
    (43588, 43595),
    (43600, 43609),
    (43616, 43638),
    (43642, 43642),
    (43646, 43695),
    (43697, 43697),
    (43701, 43702),
    (43705, 43709),
    (43712, 43712),
    (43714, 43714),
    (43739, 43741),
    (43744, 43754),
    (43762, 43764),
    (43777, 43782),
    (43785, 43790),
    (43793, 43798),
    (43808, 43814),
    (43816, 43822),
    (43824, 43866),
    (43868, 43881),
    (43888, 44002),
    (44016, 44025),
    (44032, 55203),
    (55216, 55238),
    (55243, 55291),
    (63744, 64109),
    (64112, 64217),
    (64256, 64262),
    (64275, 64279),
    (64285, 64285),
    (64287, 64296),
    (64298, 64310),
    (64312, 64316),
    (64318, 64318),
    (64320, 64321),
    (64323, 64324),
    (64326, 64433),
    (64467, 64829),
    (64848, 64911),
    (64914, 64967),
    (65008, 65019),
    (65136, 65140),
    (65142, 65276),
    (65296, 65305),
    (65313, 65338),
    (65345, 65370),
    (65382, 65470),
    (65474, 65479),
    (65482, 65487),
    (65490, 65495),
    (65498, 65500),
    (65536, 65547),
    (65549, 65574),
    (65576, 65594),
    (65596, 65597),
    (65599, 65613),
    (65616, 65629),
    (65664, 65786),
    (65799, 65843),
    (65856, 65912),
    (65930, 65931),
    (66176, 66204),
    (66208, 66256),
    (66273, 66299),
    (66304, 66339),
    (66349, 66378),
    (66384, 66421),
    (66432, 66461),
    (66464, 66499),
    (66504, 66511),
    (66513, 66517),
    (66560, 66717),
    (66720, 66729),
    (66736, 66771),
    (66776, 66811),
    (66816, 66855),
    (66864, 66915),
    (66928, 66938),
    (66940, 66954),
    (66956, 66962),
    (66964, 66965),
    (66967, 66977),
    (66979, 66993),
    (66995, 67001),
    (67003, 67004),
    (67072, 67382),
    (67392, 67413),
    (67424, 67431),
    (67456, 67461),
    (67463, 67504),
    (67506, 67514),
    (67584, 67589),
    (67592, 67592),
    (67594, 67637),
    (67639, 67640),
    (67644, 67644),
    (67647, 67669),
    (67672, 67702),
    (67705, 67742),
    (67751, 67759),
    (67808, 67826),
    (67828, 67829),
    (67835, 67867),
    (67872, 67897),
    (67968, 68023),
    (68028, 68047),
    (68050, 68096),
    (68112, 68115),
    (68117, 68119),
    (68121, 68149),
    (68160, 68168),
    (68192, 68222),
    (68224, 68255),
    (68288, 68295),
    (68297, 68324),
    (68331, 68335),
    (68352, 68405),
    (68416, 68437),
    (68440, 68466),
    (68472, 68497),
    (68521, 68527),
    (68608, 68680),
    (68736, 68786),
    (68800, 68850),
    (68858, 68899),
    (68912, 68921),
    (69216, 69246),
    (69248, 69289),
    (69296, 69297),
    (69376, 69415),
    (69424, 69445),
    (69457, 69460),
    (69488, 69505),
    (69552, 69579),
    (69600, 69622),
    (69635, 69687),
    (69714, 69743),
    (69745, 69746),
    (69749, 69749),
    (69763, 69807),
    (69840, 69864),
    (69872, 69881),
    (69891, 69926),
    (69942, 69951),
    (69956, 69956),
    (69959, 69959),
    (69968, 70002),
    (70006, 70006),
    (70019, 70066),
    (70081, 70084),
    (70096, 70106),
    (70108, 70108),
    (70113, 70132),
    (70144, 70161),
    (70163, 70187),
    (70207, 70208),
    (70272, 70278),
    (70280, 70280),
    (70282, 70285),
    (70287, 70301),
    (70303, 70312),
    (70320, 70366),
    (70384, 70393),
    (70405, 70412),
    (70415, 70416),
    (70419, 70440),
    (70442, 70448),
    (70450, 70451),
    (70453, 70457),
    (70461, 70461),
    (70480, 70480),
    (70493, 70497),
    (70656, 70708),
    (70727, 70730),
    (70736, 70745),
    (70751, 70753),
    (70784, 70831),
    (70852, 70853),
    (70855, 70855),
    (70864, 70873),
    (71040, 71086),
    (71128, 71131),
    (71168, 71215),
    (71236, 71236),
    (71248, 71257),
    (71296, 71338),
    (71352, 71352),
    (71360, 71369),
    (71424, 71450),
    (71472, 71483),
    (71488, 71494),
    (71680, 71723),
    (71840, 71922),
    (71935, 71942),
    (71945, 71945),
    (71948, 71955),
    (71957, 71958),
    (71960, 71983),
    (71999, 71999),
    (72001, 72001),
    (72016, 72025),
    (72096, 72103),
    (72106, 72144),
    (72161, 72161),
    (72163, 72163),
    (72192, 72192),
    (72203, 72242),
    (72250, 72250),
    (72272, 72272),
    (72284, 72329),
    (72349, 72349),
    (72368, 72440),
    (72704, 72712),
    (72714, 72750),
    (72768, 72768),
    (72784, 72812),
    (72818, 72847),
    (72960, 72966),
    (72968, 72969),
    (72971, 73008),
    (73030, 73030),
    (73040, 73049),
    (73056, 73061),
    (73063, 73064),
    (73066, 73097),
    (73112, 73112),
    (73120, 73129),
    (73440, 73458),
    (73474, 73474),
    (73476, 73488),
    (73490, 73523),
    (73552, 73561),
    (73648, 73648),
    (73664, 73684),
    (73728, 74649),
    (74752, 74862),
    (74880, 75075),
    (77712, 77808),
    (77824, 78895),
    (78913, 78918),
    (82944, 83526),
    (92160, 92728),
    (92736, 92766),
    (92768, 92777),
    (92784, 92862),
    (92864, 92873),
    (92880, 92909),
    (92928, 92975),
    (92992, 92995),
    (93008, 93017),
    (93019, 93025),
    (93027, 93047),
    (93053, 93071),
    (93760, 93846),
    (93952, 94026),
    (94032, 94032),
    (94099, 94111),
    (94176, 94177),
    (94179, 94179),
    (94208, 100343),
    (100352, 101589),
    (101632, 101640),
    (110576, 110579),
    (110581, 110587),
    (110589, 110590),
    (110592, 110882),
    (110898, 110898),
    (110928, 110930),
    (110933, 110933),
    (110948, 110951),
    (110960, 111355),
    (113664, 113770),
    (113776, 113788),
    (113792, 113800),
    (113808, 113817),
    (119488, 119507),
    (119520, 119539),
    (119648, 119672),
    (119808, 119892),
    (119894, 119964),
    (119966, 119967),
    (119970, 119970),
    (119973, 119974),
    (119977, 119980),
    (119982, 119993),
    (119995, 119995),
    (119997, 120003),
    (120005, 120069),
    (120071, 120074),
    (120077, 120084),
    (120086, 120092),
    (120094, 120121),
    (120123, 120126),
    (120128, 120132),
    (120134, 120134),
    (120138, 120144),
    (120146, 120485),
    (120488, 120512),
    (120514, 120538),
    (120540, 120570),
    (120572, 120596),
    (120598, 120628),
    (120630, 120654),
    (120656, 120686),
    (120688, 120712),
    (120714, 120744),
    (120746, 120770),
    (120772, 120779),
    (120782, 120831),
    (122624, 122654),
    (122661, 122666),
    (122928, 122989),
    (123136, 123180),
    (123191, 123197),
    (123200, 123209),
    (123214, 123214),
    (123536, 123565),
    (123584, 123627),
    (123632, 123641),
    (124112, 124139),
    (124144, 124153),
    (124896, 124902),
    (124904, 124907),
    (124909, 124910),
    (124912, 124926),
    (124928, 125124),
    (125127, 125135),
    (125184, 125251),
    (125259, 125259),
    (125264, 125273),
    (126065, 126123),
    (126125, 126127),
    (126129, 126132),
    (126209, 126253),
    (126255, 126269),
    (126464, 126467),
    (126469, 126495),
    (126497, 126498),
    (126500, 126500),
    (126503, 126503),
    (126505, 126514),
    (126516, 126519),
    (126521, 126521),
    (126523, 126523),
    (126530, 126530),
    (126535, 126535),
    (126537, 126537),
    (126539, 126539),
    (126541, 126543),
    (126545, 126546),
    (126548, 126548),
    (126551, 126551),
    (126553, 126553),
    (126555, 126555),
    (126557, 126557),
    (126559, 126559),
    (126561, 126562),
    (126564, 126564),
    (126567, 126570),
    (126572, 126578),
    (126580, 126583),
    (126585, 126588),
    (126590, 126590),
    (126592, 126601),
    (126603, 126619),
    (126625, 126627),
    (126629, 126633),
    (126635, 126651),
    (127232, 127244),
    (130032, 130041),
    (131072, 173791),
    (173824, 177977),
    (177984, 178205),
    (178208, 183969),
    (183984, 191456),
    (194560, 195101),
    (196608, 201546),
    (201552, 205743),
];
