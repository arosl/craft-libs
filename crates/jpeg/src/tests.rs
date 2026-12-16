use super::arith::*;
use super::idct::UpsampleStep;
use super::*;

/// The test image decoded by `zune-jpeg`, as interleaved 8-bit samples, and its size.
fn zune_decode(bytes: &[u8]) -> (Vec<u8>, (u32, u32)) {
    let mut dec = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes));
    let px = dec.decode().unwrap();
    let (w, h) = dec.dimensions().unwrap();
    (px, (w as u32, h as u32))
}

fn decode_default(bytes: &[u8]) -> Result<Decoded, Error> {
    decode(bytes, &Limits::default(), None)
}

/// `to_u8` is `clamp` then `round` (half away from zero), with NaN as 0: at every integer and
/// half step around `0..=255`, the floats next to them, and values far outside.
#[test]
fn to_u8_rounds_half_away_from_zero() {
    let mut values = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::MIN_POSITIVE, -1e30, 1e30, 8_388_607.5, 8_388_608.0];
    for k in -2..=258 {
        for v in [k as f32, k as f32 + 0.5] {
            values.extend([v, v.next_down(), v.next_up()]);
        }
    }
    for v in values {
        let expected = if v.is_nan() { 0 } else { v.clamp(0.0, 255.0).round() as u8 };
        assert_eq!(super::idct::to_u8(v), expected, "{v}");
    }
}

/// `to_u8_near` gives `to_u8`'s byte within ±2²²: at every integer and half step around the
/// colours of 8-bit samples, the floats next to them, and the ends of the range.
#[test]
fn to_u8_near_equals_to_u8() {
    let mut values = vec![-0.0, 0.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 4_194_303.5, -4_194_303.5, 1e6, -1e6];
    for k in -600..=900 {
        for v in [k as f32, k as f32 + 0.5] {
            values.extend([v, v.next_down(), v.next_up()]);
        }
    }
    for v in values {
        assert_eq!(super::idct::to_u8_near(v), super::idct::to_u8(v), "{v}");
    }
    // Outside the range the byte is unspecified, but it never panics (overflow checks are on).
    for v in [f32::MIN, -1.3e7, -3e9, 3e9, f32::MAX, f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        let _ = super::idct::to_u8_near(v);
    }
}

/// The interpolation across a component with half the columns gives the bits the general one
/// gives, at every width (odd ones end on a single column); other maps take the general one.
#[test]
fn half_width_interpolation_equals_the_general_one() {
    let mut seed = 7u32;
    for w in 1..=67usize {
        let cw = w.div_ceil(2);
        let xs = super::idct::upsample_map(w, cw, 1, 2);
        let row: Vec<f32> = (0..cw + 3)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (seed >> 8) as f32 / 65_536.0
            })
            .collect();
        let (mut general, mut half) = (vec![0.0; w], vec![0.0; w]);
        super::idct::across(&xs, &row, &mut general);
        let mut across = super::idct::Across::new(Some(&xs), w);
        across.load(&xs, 0, || row.as_slice());
        half.copy_from_slice(across.get(0));
        assert!(general.iter().zip(&half).all(|(a, b)| a.to_bits() == b.to_bits()), "width {w}");
        assert!(super::idct::half_map(&xs).is_some(), "width {w}");
    }
    for (factor, fmax) in [(1usize, 3usize), (1, 4), (3, 4)] {
        let xs = super::idct::upsample_map(40, (40 * factor).div_ceil(fmax), factor, fmax);
        assert!(super::idct::half_map(&xs).is_none(), "{factor}/{fmax}");
    }
}

// --- A test-only arithmetic encoder (T.81 D.1, F.1.4 and G.1.3), mirroring the decoder ---

struct Enc {
    out: Vec<u8>,
    c: u32,
    a: u32,
    ct: u32,
    stacked: u32,
    b: Option<u8>,
}

impl Enc {
    fn new() -> Self {
        Enc { out: Vec::new(), c: 0, a: 0x10000, ct: 11, stacked: 0, b: None }
    }

    fn emit(&mut self, v: u8) {
        self.out.push(v);
        if v == 0xFF {
            self.out.push(0);
        }
    }

    fn byte_out(&mut self) {
        let t = self.c >> 19;
        if t > 0xFF {
            let b = self.b.unwrap() + 1;
            self.emit(b);
            for _ in 0..self.stacked {
                self.emit(0);
            }
            self.stacked = 0;
            self.b = Some((t & 0xFF) as u8);
        } else if t == 0xFF {
            self.stacked += 1;
        } else {
            if let Some(b) = self.b {
                self.emit(b);
            }
            for _ in 0..self.stacked {
                self.emit(0xFF);
            }
            self.stacked = 0;
            self.b = Some(t as u8);
        }
        self.c &= 0x7FFFF;
    }

    fn renorm(&mut self) {
        while self.a < 0x8000 {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byte_out();
                self.ct = 8;
            }
        }
    }

    fn code(&mut self, st: &mut u8, d: u8) {
        let mps = *st >> 7;
        let (qe, nlps, nmps, switch) = QE[usize::from(*st & 0x7F)];
        self.a -= qe;
        if d == mps {
            if self.a < 0x8000 {
                if self.a < qe {
                    self.c += self.a;
                    self.a = qe;
                }
                *st = nmps | (mps << 7);
                self.renorm();
            }
        } else {
            if self.a >= qe {
                self.c += self.a;
                self.a = qe;
            }
            *st = nlps | ((mps ^ u8::from(switch)) << 7);
            self.renorm();
        }
    }

    fn code_fixed(&mut self, d: u8) {
        let mut st = 0;
        self.code(&mut st, d);
    }

    fn finish(mut self) -> Vec<u8> {
        let mut t = (self.c + self.a - 1) & 0xFFFF_0000;
        if t < self.c {
            t += 0x8000;
        }
        self.c = t << self.ct;
        self.byte_out();
        self.c <<= 8;
        self.byte_out();
        if let Some(b) = self.b {
            self.emit(b);
        }
        for _ in 0..self.stacked {
            self.emit(0xFF);
        }
        // Trailing zero bytes are dropped, as libjpeg's encoder does; the decoder supplies
        // zeros at the marker. A zero right after `FF` is stuffing and stays.
        while self.out.last() == Some(&0) && self.out.len().checked_sub(2).map(|i| self.out[i]) != Some(0xFF) {
            self.out.pop();
        }
        self.out
    }
}

/// Arithmetic conditioning of one entropy table: DC (L, U) and AC Kx (F.1.4.4).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Cond {
    l: u8,
    u: u8,
    kx: u8,
}

/// The conditioning in force without a DAC segment (B.2.4.3).
const DEFAULT_COND: Cond = Cond { l: 0, u: 1, kx: 5 };

/// Statistics per entropy table, DC prediction and context per scan component.
struct EncScan {
    dc: [[u8; 64]; 4],
    ac: [[u8; 256]; 4],
    ctx: [usize; 4],
    pred: [i32; 4],
    cond: [Cond; 4],
}

impl EncScan {
    fn new(cond: [Cond; 4]) -> Self {
        EncScan { dc: [[0; 64]; 4], ac: [[0; 256]; 4], ctx: [0; 4], pred: [0; 4], cond }
    }

    /// Encode_DC_DIFF of scan component `sc` with DC table `t`.
    fn dc(&mut self, e: &mut Enc, sc: usize, t: usize, value: i32) {
        let diff = value - self.pred[sc];
        self.pred[sc] = value;
        let st = &mut self.dc[t];
        let s0 = self.ctx[sc];
        if diff == 0 {
            e.code(&mut st[s0], 0);
            self.ctx[sc] = 0;
            return;
        }
        e.code(&mut st[s0], 1);
        let sign = u8::from(diff < 0);
        e.code(&mut st[s0 + 1], sign);
        let sp = s0 + 2 + usize::from(sign);
        let sz = diff.unsigned_abs() - 1;
        let mut m = 0u32;
        if sz == 0 {
            e.code(&mut st[sp], 0);
        } else {
            e.code(&mut st[sp], 1);
            m = 1;
            let mut s = 20;
            while m << 1 <= sz {
                e.code(&mut st[s], 1);
                m <<= 1;
                s += 1;
            }
            e.code(&mut st[s], 0);
            let mut bit = m >> 1;
            while bit != 0 {
                e.code(&mut st[s + 14], u8::from(sz & bit != 0));
                bit >>= 1;
            }
        }
        // Conditioning category as libjpeg's jcarith.c computes it, from the magnitude
        // category `m` rather than the difference.
        let Cond { l, u, .. } = self.cond[t];
        self.ctx[sc] = if m < (1 << l) >> 1 {
            0
        } else if m > (1 << u) >> 1 {
            12 + 4 * usize::from(sign)
        } else {
            4 + 4 * usize::from(sign)
        };
    }

    /// Encode_AC_coefficients with AC table `t` over `ss..=se` of the coefficients scaled down
    /// by `al`.
    fn ac(&mut self, e: &mut Enc, t: usize, blk: &[i32; 64], ss: usize, se: usize, al: u8) {
        let kx = usize::from(self.cond[t].kx);
        let st = &mut self.ac[t];
        let v = |k: usize| if blk[k] < 0 { -((-blk[k]) >> al) } else { blk[k] >> al };
        let last = (ss..=se).rev().find(|&k| v(k) != 0);
        let mut k = ss;
        while k <= se {
            if last.is_none_or(|l| k > l) {
                e.code(&mut st[3 * (k - 1)], 1);
                return;
            }
            e.code(&mut st[3 * (k - 1)], 0);
            while v(k) == 0 {
                e.code(&mut st[3 * (k - 1) + 1], 0);
                k += 1;
            }
            e.code(&mut st[3 * (k - 1) + 1], 1);
            e.code_fixed(u8::from(v(k) < 0));
            let sz = v(k).unsigned_abs() - 1;
            let sp = 3 * (k - 1) + 2;
            if sz == 0 {
                e.code(&mut st[sp], 0);
            } else {
                e.code(&mut st[sp], 1);
                if sz == 1 {
                    e.code(&mut st[sp], 0);
                } else {
                    e.code(&mut st[sp], 1);
                    let mut m = 2u32;
                    let mut s = if k <= kx { 189 } else { 217 };
                    while m << 1 <= sz {
                        e.code(&mut st[s], 1);
                        m <<= 1;
                        s += 1;
                    }
                    e.code(&mut st[s], 0);
                    let mut bit = m >> 1;
                    while bit != 0 {
                        e.code(&mut st[s + 14], u8::from(sz & bit != 0));
                        bit >>= 1;
                    }
                }
            }
            k += 1;
        }
    }

    /// Successive approximation of AC coefficients with table `t`: bit `al` of each (G.1.3.3).
    fn ac_refine(&mut self, e: &mut Enc, t: usize, blk: &[i32; 64], ss: usize, se: usize, al: u8) {
        let st = &mut self.ac[t];
        let prior = |k: usize| blk[k].unsigned_abs() >> (al + 1) != 0;
        let now = |k: usize| blk[k].unsigned_abs() >> al != 0;
        let eob_prev = (ss..=se).rev().find(|&k| prior(k)).map_or(ss, |k| k + 1);
        let eob_now = (ss..=se).rev().find(|&k| now(k)).map_or(ss, |k| k + 1);
        let mut k = ss;
        while k <= se {
            if k >= eob_prev {
                if k >= eob_now {
                    e.code(&mut st[3 * (k - 1)], 1);
                    return;
                }
                e.code(&mut st[3 * (k - 1)], 0);
            }
            loop {
                if prior(k) {
                    e.code(&mut st[3 * (k - 1) + 2], ((blk[k].unsigned_abs() >> al) & 1) as u8);
                    break;
                }
                if now(k) {
                    e.code(&mut st[3 * (k - 1) + 1], 1);
                    e.code_fixed(u8::from(blk[k] < 0));
                    break;
                }
                e.code(&mut st[3 * (k - 1) + 1], 0);
                k += 1;
            }
            k += 1;
        }
    }
}

/// Deterministic pseudo-random coefficients: mostly small, zero runs, a few large.
fn coefficients(n: usize, seed: u32, big: i32) -> Vec<[i32; 64]> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s >> 8
    };
    (0..n)
        .map(|_| {
            let mut b = [0i32; 64];
            b[0] = (next() % (2 * big as u32 + 1)) as i32 - big;
            for v in b.iter_mut().skip(1) {
                let mag = match next() % 100 {
                    0..=59 => 0,
                    60..=89 => 1 + (next() % 4) as i32,
                    90..=97 => 1 + (next() % 60) as i32,
                    _ => 1 + (next() % big as u32) as i32,
                };
                *v = if next() % 2 == 0 { mag } else { -mag };
            }
            if next() % 3 == 0 {
                for v in &mut b[20..] {
                    *v = 0;
                }
            }
            b
        })
        .collect()
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// A component of a test frame: id, sampling factors, quantization table slot, and the
/// coefficients of its block grid padded to whole MCUs, row-major.
struct TestComp {
    id: u8,
    h: usize,
    v: usize,
    tq: u8,
    blocks: Vec<[i32; 64]>,
}

/// A scan of a test frame: frame component indexes, `(ss, se, ah, al)`, and segments
/// written just before its header.
struct TestScan {
    comps: Vec<usize>,
    band: (usize, usize, u8, u8),
    before: Vec<u8>,
}

/// An arithmetic-coded frame (SOF9, or SOF10 when `progressive`). Component `ci` uses entropy
/// tables `min(ci, 1)`, as libjpeg's defaults do; a DAC segment is written for the tables
/// whose `cond` isn't the default, and quantization slot 0 holds all ones until a scan's
/// `before` replaces it.
struct TestFrame {
    precision: u8,
    progressive: bool,
    width: usize,
    height: usize,
    comps: Vec<TestComp>,
    cond: [Cond; 4],
    ri: usize,
    scans: Vec<TestScan>,
}

impl TestFrame {
    fn encode(&self) -> Vec<u8> {
        let mut s = vec![0xFF, 0xD8];
        let mut dqt = vec![0u8];
        dqt.extend([1u8; 64]);
        segment(&mut s, 0xDB, &dqt);
        let mut sof = vec![self.precision];
        sof.extend((self.height as u16).to_be_bytes());
        sof.extend((self.width as u16).to_be_bytes());
        sof.push(self.comps.len() as u8);
        for c in &self.comps {
            sof.extend([c.id, (c.h << 4 | c.v) as u8, c.tq]);
        }
        segment(&mut s, if self.progressive { 0xCA } else { 0xC9 }, &sof);
        let mut dac = Vec::new();
        for (t, c) in self.cond.iter().enumerate().filter(|(_, c)| **c != DEFAULT_COND) {
            dac.extend([t as u8, c.l | c.u << 4, 0x10 | t as u8, c.kx]);
        }
        if !dac.is_empty() {
            segment(&mut s, 0xCC, &dac);
        }
        if self.ri > 0 {
            segment(&mut s, 0xDD, &(self.ri as u16).to_be_bytes());
        }
        let hmax = self.comps.iter().map(|c| c.h).max().unwrap();
        let vmax = self.comps.iter().map(|c| c.v).max().unwrap();
        let mcux = self.width.div_ceil(8 * hmax);
        let mcuy = self.height.div_ceil(8 * vmax);
        for scan in &self.scans {
            s.extend(&scan.before);
            let (ss, se, ah, al) = scan.band;
            let mut sos = vec![scan.comps.len() as u8];
            for &ci in &scan.comps {
                let t = ci.min(1) as u8;
                sos.extend([self.comps[ci].id, t << 4 | t]);
            }
            sos.extend([ss as u8, se as u8, ah << 4 | al]);
            segment(&mut s, 0xDA, &sos);
            // Blocks in coding order (A.2): `(scan component, block)` for each MCU.
            let mut mcus: Vec<Vec<(usize, &[i32; 64])>> = Vec::new();
            if let [ci] = scan.comps[..] {
                let c = &self.comps[ci];
                let bw = mcux * c.h;
                let (cw, ch) = ((self.width * c.h).div_ceil(hmax), (self.height * c.v).div_ceil(vmax));
                for by in 0..ch.div_ceil(8) {
                    for bx in 0..cw.div_ceil(8) {
                        mcus.push(vec![(0, &c.blocks[by * bw + bx])]);
                    }
                }
            } else {
                for my in 0..mcuy {
                    for mx in 0..mcux {
                        let mut mcu = Vec::new();
                        for (sc, &ci) in scan.comps.iter().enumerate() {
                            let c = &self.comps[ci];
                            for by in my * c.v..(my + 1) * c.v {
                                for bx in mx * c.h..(mx + 1) * c.h {
                                    mcu.push((sc, &c.blocks[by * mcux * c.h + bx]));
                                }
                            }
                        }
                        mcus.push(mcu);
                    }
                }
            }
            let mut e = Enc::new();
            let mut st = EncScan::new(self.cond);
            let mut rst = 0u8;
            for (n, mcu) in mcus.iter().enumerate() {
                if self.ri > 0 && n > 0 && n % self.ri == 0 {
                    s.extend(std::mem::replace(&mut e, Enc::new()).finish());
                    s.extend([0xFF, 0xD0 + rst]);
                    rst = (rst + 1) & 7;
                    st = EncScan::new(self.cond);
                }
                for &(sc, blk) in mcu {
                    let t = scan.comps[sc].min(1);
                    match (self.progressive, ss, ah) {
                        (false, _, _) => {
                            st.dc(&mut e, sc, t, blk[0]);
                            st.ac(&mut e, t, blk, 1, 63, 0);
                        }
                        (true, 0, 0) => st.dc(&mut e, sc, t, blk[0] >> al),
                        (true, 0, _) => e.code_fixed(((blk[0] >> al) & 1) as u8),
                        (true, _, 0) => st.ac(&mut e, t, blk, ss, se, al),
                        (true, _, _) => st.ac_refine(&mut e, t, blk, ss, se, al),
                    }
                }
            }
            s.extend(e.finish());
        }
        s.extend([0xFF, 0xD9]);
        s
    }
}

/// A gray SOF9 stream (SOF10 when there are several scans) holding `blocks` (`bw` × `bh`),
/// with the scans `(ss, se, ah, al)` and restart interval `ri` (in MCUs).
fn arith_stream(precision: u8, bw: usize, bh: usize, blocks: &[[i32; 64]], scans: &[(usize, usize, u8, u8)], ri: usize) -> Vec<u8> {
    TestFrame {
        precision,
        progressive: scans.len() > 1,
        width: bw * 8,
        height: bh * 8,
        comps: vec![TestComp { id: 1, h: 1, v: 1, tq: 0, blocks: blocks.to_vec() }],
        cond: [DEFAULT_COND; 4],
        ri,
        scans: scans.iter().map(|&band| TestScan { comps: vec![0], band, before: Vec::new() }).collect(),
    }
    .encode()
}

/// Every component's coefficients, and whether the stream was damaged.
fn decoded_components(stream: &[u8]) -> (Vec<Vec<[i32; 64]>>, bool) {
    let (frame, _, damaged) = decode_coefficients(stream, &Limits::default()).unwrap();
    (frame.comps.into_iter().map(|c| c.coefs).collect(), damaged)
}

/// Interleaved scans of a subsampled frame (2×2 luma, two 1×1 chroma components sharing
/// entropy table 1 with non-default conditioning), sequential with and without restarts, and
/// progressive.
#[test]
fn arithmetic_interleaved_subsampled_round_trips() {
    let comps = |seed: u32| {
        vec![
            TestComp { id: 1, h: 2, v: 2, tq: 0, blocks: coefficients(8, seed, 800) },
            TestComp { id: 2, h: 1, v: 1, tq: 0, blocks: coefficients(2, seed + 1, 300) },
            TestComp { id: 3, h: 1, v: 1, tq: 0, blocks: coefficients(2, seed + 2, 300) },
        ]
    };
    let cond = [DEFAULT_COND, Cond { l: 1, u: 3, kx: 8 }, DEFAULT_COND, DEFAULT_COND];
    let scan = |comps: &[usize], band| TestScan { comps: comps.to_vec(), band, before: Vec::new() };
    let progressive = vec![
        scan(&[0, 1, 2], (0, 0, 0, 1)),
        scan(&[0], (1, 63, 0, 0)),
        scan(&[2], (1, 63, 0, 0)),
        scan(&[1], (1, 63, 0, 0)),
        scan(&[0, 1, 2], (0, 0, 1, 0)),
    ];
    for (seed, ri, scans) in [(1, 0, vec![scan(&[0, 1, 2], (0, 63, 0, 0))]), (2, 1, vec![scan(&[0, 1, 2], (0, 63, 0, 0))]), (3, 0, progressive)] {
        let frame = TestFrame { precision: 8, progressive: scans.len() > 1, width: 32, height: 16, comps: comps(seed), cond, ri, scans };
        let (got, damaged) = decoded_components(&frame.encode());
        assert!(!damaged, "seed {seed}");
        for (c, want) in got.iter().zip(&frame.comps) {
            assert_eq!(c, &want.blocks, "seed {seed} component {}", want.id);
        }
    }
}

/// Each component dequantizes with the table in its slot at its first scan, not the one the
/// slot holds when the stream ends.
#[test]
fn quantization_tables_are_latched_at_the_first_scan() {
    // DC-only blocks: sample = DC × q₀ / 8 + 128.
    let mut blk = [0i32; 64];
    blk[0] = 40;
    let dqt = |q0: u8| {
        let mut body = vec![0u8, q0];
        body.extend([1u8; 63]);
        let mut seg = Vec::new();
        segment(&mut seg, 0xDB, &body);
        seg
    };
    let stream = TestFrame {
        precision: 8,
        progressive: false,
        width: 16,
        height: 16,
        comps: b"RGB".iter().map(|&id| TestComp { id, h: 1, v: 1, tq: 0, blocks: vec![blk; 4] }).collect(),
        cond: [DEFAULT_COND; 4],
        ri: 0,
        scans: [2, 4, 8].iter().enumerate().map(|(ci, &q0)| TestScan { comps: vec![ci], band: (0, 63, 0, 0), before: dqt(q0) }).collect(),
    }
    .encode();
    let img = decode_default(&stream).unwrap();
    assert!(!img.damaged);
    let Samples::U8(px) = &img.samples else { panic!("16-bit samples") };
    assert!(px.chunks(3).all(|p| p == [138, 148, 168]), "{:?}", &px[..3]);
}

/// A 12-bit SOF1 stream built by hand: one 8×8 gray block with only a DC coefficient. The DC
/// table has one code (`0`, category 13), the AC table one (`0`, end of block).
fn twelve_bit_huffman_block() -> Vec<u8> {
    let mut s = vec![0xFF, 0xD8];
    let mut dqt = vec![0u8];
    dqt.extend([1u8; 64]);
    segment(&mut s, 0xDB, &dqt);
    segment(&mut s, 0xC1, &[12, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    let mut dht = vec![0x00, 1];
    dht.extend([0u8; 15]);
    dht.push(13);
    dht.extend([0x10, 1]);
    dht.extend([0u8; 15]);
    dht.push(0x00);
    segment(&mut s, 0xC4, &dht);
    segment(&mut s, 0xDA, &[1, 1, 0x00, 0, 63, 0]);
    // DC = 7616 → sample 7616 / 8 + 2048 = 3000. Bits: `0`, 7616 in 13 bits, `0`, one pad `1`.
    let word: u16 = (7616 << 2) | 1;
    s.extend(word.to_be_bytes());
    s.extend([0xFF, 0xD9]);
    s
}

/// Where the entropy-coded data of the last scan starts.
fn last_scan_data(s: &[u8]) -> usize {
    let sos = s.windows(2).rposition(|p| p == [0xFF, 0xDA]).unwrap();
    sos + 2 + usize::from(u16::from_be_bytes([s[sos + 2], s[sos + 3]]))
}

/// A Huffman scan whose entropy data runs out is not a clean image, even with EOI present:
/// the zero padding supplied at the marker must not be decoded as real coefficients.
#[test]
fn huffman_scan_out_of_data_is_not_clean() {
    let full = twelve_bit_huffman_block();
    let data = last_scan_data(&full);
    for keep in 0..2 {
        let mut s = full[..data + keep].to_vec();
        s.extend([0xFF, 0xD9]);
        assert!(decode_default(&s).is_err(), "keep {keep}");
    }
    // A multi-MCU scan cut in half, EOI kept, decodes as damaged.
    let (w, h) = (64usize, 64usize);
    let rgb: Vec<u8> = (0..w * h).flat_map(|i| [(i % w * 4) as u8, (i / w * 4) as u8, (i * 7) as u8]).collect();
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 90).encode(&rgb, w as u16, h as u16, jpeg_encoder::ColorType::Rgb).unwrap();
    let sof = out.windows(2).position(|p| p == [0xFF, 0xC0]).unwrap();
    out[sof + 1] = 0xC1;
    let data = last_scan_data(&out);
    let end = out.len() - 2;
    let mut cut = out[..data + (end - data) / 2].to_vec();
    if cut.last() == Some(&0xFF) {
        cut.pop();
    }
    cut.extend([0xFF, 0xD9]);
    assert!(!decode(&out, &Limits::default(), None).unwrap().damaged);
    assert!(decode(&cut, &Limits::default(), None).unwrap().damaged);
}

/// The Huffman reader and sequential block decoding of F.2.2 one bit at a time (F.2.2.3–F.2.2.5),
/// with a 32-bit buffer: the reference for [`huffman::HuffmanScan`], which reads codes, and codes
/// with their coefficient, through lookahead tables and a 64-bit buffer.
struct BitAtATime<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u32,
    n: u32,
    pad: u32,
    exhausted: bool,
}

impl BitAtATime<'_> {
    fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        while self.n <= 24 {
            let v = scan::next_byte(self.d, &mut self.pos).unwrap_or_else(|| {
                self.pad += 8;
                0
            });
            self.acc |= u32::from(v) << (24 - self.n);
            self.n += 8;
        }
        if n > self.n.saturating_sub(self.pad) {
            self.exhausted = true;
        }
        let v = self.acc >> (32 - n);
        self.acc <<= n;
        self.n -= n;
        self.pad = self.pad.min(self.n);
        v
    }

    fn decode(&mut self, h: &huffman::Huffman) -> Result<u8, Error> {
        let mut code = 0i32;
        for l in 1..=16 {
            code = (code << 1) | self.get(1) as i32;
            if code <= h.maxcode[l] {
                let idx = h.valptr[l] + code - h.mincode[l];
                return usize::try_from(idx).ok().and_then(|i| h.values.get(i)).copied().ok_or_else(|| err("bad Huffman code"));
            }
        }
        Err(err("bad Huffman code"))
    }

    fn block(&mut self, dc: &huffman::Huffman, ac: &huffman::Huffman, pred: &mut i32, blk: &mut [i32; 64]) -> Result<(), Error> {
        let t = u32::from(self.decode(dc)?);
        if t > 15 {
            return Err(err("bad DC difference category"));
        }
        *pred = pred.wrapping_add(huffman::extend(self.get(t), t));
        blk[0] = *pred;
        let mut k = 1;
        while k < 64 {
            let rs = self.decode(ac)?;
            let (r, s) = (usize::from(rs >> 4), u32::from(rs & 15));
            if s == 0 {
                if r != 15 {
                    break;
                }
                k += 16;
                continue;
            }
            k += r;
            let slot = blk.get_mut(k).ok_or_else(|| err("AC coefficient past the end of the block"))?;
            *slot = huffman::extend(self.get(s), s);
            k += 1;
        }
        if self.exhausted {
            return Err(err("entropy-coded data ends before the scan does"));
        }
        Ok(())
    }

    /// [`huffman::Bits::data_left`] of this reader.
    fn data_left(&self) -> bool {
        if self.n.saturating_sub(self.pad) >= 8 {
            return true;
        }
        let mut p = self.pos;
        while self.d.get(p) == Some(&0xFF) {
            p += 1;
        }
        self.d.get(p).is_some_and(|&v| p == self.pos || v == 0x00)
    }
}

/// Sequential blocks decode as the bit-at-a-time procedure decodes them, block after block of
/// one stream up to the first error: the same coefficients, predictor, error and data left, and
/// the AC indices written are those of the non-zero coefficients. The tables have codes up to 16
/// bits long (past the lookahead), gaps and values of any size and run; the streams are random,
/// with stuffed `FF 00` bytes, fill bytes, restart and other markers, and ends at any point.
#[test]
fn sequential_blocks_decode_as_the_bit_at_a_time_procedure() {
    let mut seed = 0x2545_f491u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    // Nearly complete code sets (some codes left over), from length 1 or 8 on.
    let mut table = |dc: bool, shortest: usize| {
        let (mut counts, mut room, mut total) = ([0u8; 16], 1u32 << 16, 0u32);
        for (l, c) in (1..=16usize).zip(counts.iter_mut()) {
            let fit = (room >> (16 - l)).min(256 - total);
            let n = match l {
                16 => fit.saturating_sub(next() % 3),
                _ if l < shortest => 0,
                _ => next() % (fit.min(6) + 1),
            };
            *c = n as u8;
            (room, total) = (room - (n << (16 - l)), total + n);
        }
        let values: Vec<u8> = (0..total)
            .map(|_| match (dc, next() % 16) {
                (_, 0) => next() as u8,
                (true, _) => (next() % 12) as u8,
                (false, 1 | 2) => 0x00,
                (false, 3) => 0xF0,
                (false, _) => ((next() % 16) << 4 | (next() % 10 + 1)) as u8,
            })
            .collect();
        huffman::Huffman::new(&counts, &values)
    };
    let tables: Vec<(huffman::Huffman, huffman::Huffman)> = (0..24)
        .filter_map(|i| Some((table(true, if i % 4 == 0 { 8 } else { 1 }).ok()?, table(false, if i % 3 == 0 { 8 } else { 1 }).ok()?)))
        .collect();
    assert!(tables.len() > 20);
    let mut rng = 0x9e37_79b9u32;
    let mut byte = move || {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (rng >> 24) as u8
    };
    let (mut blocks, mut errors) = (0, 0);
    for case in 0..600 {
        let (dc, ac) = (&tables[case % tables.len()].0, &tables[(case * 7 + 3) % tables.len()].1);
        let len = usize::from(byte()) * 2;
        let mut d = Vec::with_capacity(len + 2);
        while d.len() < len {
            match byte() {
                0..=4 => d.extend([0xFF, 0x00]),
                5 => d.extend([0xFF, 0xFF, 0x00]),
                6 if case % 3 == 0 => d.extend([0xFF, 0xD0 + byte() % 8]),
                7 if case % 5 == 0 => d.extend([0xFF, 0xD9]),
                v => d.push(if v == 0xFF { 0xFE } else { v }),
            }
        }
        let mut new = huffman::HuffmanScan { bits: huffman::Bits::new(&d), tables: vec![(dc, ac)], pred: [0; 4], ac: [0; 64], written: 0 };
        let mut old = BitAtATime { d: &d, pos: 0, acc: 0, n: 0, pad: 0, exhausted: false };
        let mut pred = 0;
        for _ in 0..64 {
            let (mut a, mut b) = ([0i32; 64], [0i32; 64]);
            let got = scan::ScanDecoder::block(&mut new, 0, &mut a);
            let want = old.block(dc, ac, &mut pred, &mut b);
            blocks += 1;
            assert_eq!(got, want, "case {case}");
            assert_eq!((a, new.pred[0]), (b, pred), "case {case}");
            let nonzero: Vec<u8> = (1..64u8).filter(|&k| b[usize::from(k)] != 0).collect();
            assert_eq!(new.written(), nonzero.as_slice(), "case {case}");
            assert_eq!(new.bits.data_left(), old.data_left(), "case {case}");
            if want.is_err() {
                errors += 1;
                break;
            }
        }
    }
    // Both outcomes are common, so both paths are compared.
    assert!(errors > 100 && blocks > 2 * errors, "{blocks} blocks, {errors} errors");
}

/// The reduced inverse transform gives the bits of its definition: each sample the sum, from 0
/// and in order, of the `n`-point basis times the dequantized coefficients, rows first.
#[test]
fn reduced_transform_equals_its_definition() {
    let mut seed = 11u32;
    for n in [4usize, 2, 1] {
        let basis = idct::idct_basis_n(n);
        let t: Vec<Vec<f32>> = (0..n)
            .map(|x| {
                (0..n)
                    .map(|u| {
                        let c = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                        c / 2.0 * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / (2 * n) as f32).cos()
                    })
                    .collect()
            })
            .collect();
        for case in 0..400 {
            let mut blk = [0i32; 64];
            let mut q = [1u16; 64];
            for k in 0..64 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                q[k] = (seed >> 20) as u16 % 99 + 1;
                if k == 0 || (seed >> 8).is_multiple_of(2 + case % 9) {
                    blk[k] = ((seed >> 10) % 2047) as i32 - 1023;
                }
            }
            let ac: Vec<u8> = (1..64u8).filter(|&k| blk[usize::from(k)] != 0).collect();
            let mut f = vec![vec![0f32; n]; n];
            for (k, &z) in ZIGZAG.iter().enumerate() {
                if z / 8 < n && z % 8 < n {
                    f[z / 8][z % 8] = blk[k] as f32 * f32::from(q[k]);
                }
            }
            let dc_only = ac.is_empty() || n == 1;
            let mut want = vec![0f32; n * n];
            for y in 0..n {
                for x in 0..n {
                    want[y * n + x] = if dc_only {
                        let t = t[0][0];
                        (t * (t * (blk[0] as f32 * f32::from(q[0]))) + 128.0).clamp(0.0, 255.0)
                    } else {
                        let r = |v: usize| (0..n).fold(0.0f32, |a, u| a + t[x][u] * f[v][u]);
                        ((0..n).fold(0.0f32, |a, v| a + t[y][v] * r(v)) + 128.0).clamp(0.0, 255.0)
                    };
                }
            }
            for list in [&ac[..], &idct::ALL_AC[..]] {
                let mut got = vec![0f32; n * n];
                idct::idct_block_scaled(&blk, list, &q, &basis, 255.0, &mut got, n);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n {n} case {case}"
                );
            }
        }
    }
}

/// A baseline file from `jpeg-encoder`, relabeled SOF1, decodes like zune decodes the original.
#[test]
fn extended_huffman_matches_zune_on_baseline_data() {
    let (w, h) = (37u16, 29u16);
    let rgb: Vec<u8> = (0..usize::from(w) * usize::from(h))
        .flat_map(|i| {
            let (x, y) = (i % usize::from(w), i / usize::from(w));
            [(x * 7) as u8, (y * 9) as u8, ((x + y) * 3) as u8]
        })
        .collect();
    for (sampling, restart) in
        [(jpeg_encoder::SamplingFactor::R_4_2_0, 0u16), (jpeg_encoder::SamplingFactor::R_4_4_4, 3), (jpeg_encoder::SamplingFactor::R_4_2_2, 1)]
    {
        let mut out = Vec::new();
        let mut enc = jpeg_encoder::Encoder::new(&mut out, 90);
        enc.set_sampling_factor(sampling);
        if restart > 0 {
            enc.set_restart_interval(restart);
        }
        enc.encode(&rgb, w, h, jpeg_encoder::ColorType::Rgb).unwrap();
        let (zune, _) = zune_decode(&out);
        let sof = out.windows(2).position(|p| p == [0xFF, 0xC0]).unwrap();
        out[sof + 1] = 0xC1;
        let ours = decode(&out, &Limits::default(), None).unwrap();
        assert_eq!((ours.width, ours.height, ours.components), (u32::from(w), u32::from(h), 3));
        assert!(!ours.damaged);
        let Samples::U8(data) = &ours.samples else { panic!("16-bit samples") };
        let mad = data.iter().zip(&zune).map(|(&a, &b)| f32::from(a.abs_diff(b))).sum::<f32>() / data.len() as f32;
        assert!(mad < 1.5, "{sampling:?} restart {restart}: mean abs diff {mad}");
    }
}

#[test]
fn progressive_huffman_matches_zune() {
    let bytes = include_bytes!("../tests/data/testorig-huffman-progressive.jpg");
    let (reference, (w, h)) = zune_decode(bytes);
    let ours = decode_default(bytes).unwrap();
    assert_eq!((ours.width, ours.height, ours.components), (w, h, 3));
    assert!(!ours.damaged);
    let Samples::U8(samples) = ours.samples else { panic!("8-bit fixture decoded with another precision") };
    let mad = samples.iter().zip(&reference).map(|(&a, &b)| f32::from(a.abs_diff(b))).sum::<f32>() / samples.len() as f32;
    assert!(mad < 2.0, "mean absolute difference {mad}");
}

#[test]
fn avi1_default_huffman_tables_restore_a_missing_dht() {
    let fixture = include_bytes!("../tests/data/testorig.jpg");
    let mut without = fixture[..2].to_vec();
    let mut at = 2;
    while at + 1 < fixture.len() {
        if fixture[at] != 0xFF {
            break;
        }
        let marker = fixture[at + 1];
        if marker == 0xDA {
            without.extend_from_slice(&fixture[at..]);
            break;
        }
        if marker == 0xC4 {
            let len = usize::from(u16::from_be_bytes([fixture[at + 2], fixture[at + 3]]));
            at += 2 + len;
        } else if (0xD0..=0xD9).contains(&marker) || marker == 0x01 {
            without.extend_from_slice(&fixture[at..at + 2]);
            at += 2;
        } else {
            let len = usize::from(u16::from_be_bytes([fixture[at + 2], fixture[at + 3]]));
            without.extend_from_slice(&fixture[at..at + 2 + len]);
            at += 2 + len;
        }
    }
    assert!(matches!(with_avi1_default_huffman(&without), std::borrow::Cow::Owned(_)));
    let restored = with_avi1_default_huffman(&without);
    let decoded = decode_default(&restored).unwrap();
    let expected = decode_default(fixture).unwrap();
    assert_eq!(decoded, expected);
    assert!(matches!(with_avi1_default_huffman(fixture), std::borrow::Cow::Borrowed(_)));
}

#[test]
fn limits_are_checked_before_allocating() {
    let mut s = vec![0xFF, 0xD8];
    segment(&mut s, 0xC9, &[8, 0xFF, 0xFF, 0xFF, 0xFF, 3, 1, 0x44, 0, 2, 0x11, 0, 3, 0x11, 0]);
    let small = Limits { max_alloc: 1 << 20, ..Limits::default() };
    assert!(matches!(decode(&s, &small, None), Err(Error::LimitExceeded(_))));
    // 64×64 gray: 32 KiB of coefficients and plane, 4 KiB of output and 128 upsampling steps,
    // each under the limit alone but not together.
    let stream = arith_stream(8, 8, 8, &coefficients(64, 1, 100), &[(0, 63, 0, 0)], 0);
    let all = (36 << 10) + 128 * size_of::<UpsampleStep>() as u64;
    for (max_alloc, ok) in [(all, true), (all - 1, false), (36 << 10, false), (32 << 10, false)] {
        let limits = Limits { max_alloc, ..Limits::default() };
        assert_eq!(decode(&stream, &limits, None).is_ok(), ok, "max_alloc {max_alloc}");
    }
}

#[test]
fn reduced_decoding_scales_dimensions_and_samples() {
    let mut rgb = Vec::with_capacity(32 * 24 * 3);
    for _ in 0..32 * 24 {
        rgb.extend_from_slice(&[200, 100, 50]);
    }
    let mut encoded = Vec::new();
    jpeg_encoder::Encoder::new(&mut encoded, 95).encode(&rgb, 32, 24, jpeg_encoder::ColorType::Rgb).unwrap();

    let limits = Limits::default();
    assert!(reduced_estimate(&encoded, &limits, 0).is_err());
    assert!(reduced_estimate(&encoded, &limits, 4).is_err());
    assert!(decode_reduced(&encoded, &limits, None, 0).is_err());
    assert!(decode_reduced(&encoded, &limits, None, 4).is_err());

    for shrink in 1..=MAX_SHRINK {
        let (ew, eh, est_bytes) = reduced_estimate(&encoded, &limits, shrink).unwrap();
        let dec = decode_reduced(&encoded, &limits, None, shrink).unwrap();
        assert_eq!((dec.width, dec.height), (32u32.div_ceil(1 << shrink), 24u32.div_ceil(1 << shrink)));
        assert_eq!((dec.width, dec.height), (ew, eh));
        assert!(est_bytes > 0);
        assert_eq!(dec.components, 3);
        let Samples::U8(samples) = dec.samples else { panic!("expected U8") };
        assert_eq!(samples.len(), (ew * eh * 3) as usize);
        for px in samples.as_chunks::<3>().0 {
            assert!((px[0] as i32 - 200).abs() <= 5, "r={}", px[0]);
            assert!((px[1] as i32 - 100).abs() <= 5, "g={}", px[1]);
            assert!((px[2] as i32 - 50).abs() <= 5, "b={}", px[2]);
        }
    }
}
