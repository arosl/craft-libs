//! Huffman entropy decoding: code tables, the bit reader and the Huffman scan decoder.

use super::arith::ArithMode;
use super::scan::{ScanDecoder, next_byte, skip_restart};
use super::{Error, err};

/// A Huffman table in the decoding form of F.2.2.3 (`MAXCODE`, `VALPTR`, `MINCODE`).
#[derive(Clone)]
pub(super) struct Huffman {
    pub(super) maxcode: [i32; 17],
    pub(super) valptr: [i32; 17],
    pub(super) mincode: [i32; 17],
    pub(super) values: Vec<u8>,
    /// For each value of the next [`LOOKAHEAD`] bits, the code they begin with, or 0 when it is
    /// longer (or not a code): its length (bits 0–3) and value (bits 8–15). When the value's low
    /// four bits `s` (a difference category, or an AC coefficient's size) are not zero and the code
    /// and the `s` bits after it fit in the lookahead, also their total length (bits 4–7) and
    /// `EXTEND` of those `s` bits (bits 16–31, signed). Built from the procedure of
    /// [`Huffman::decode`] itself, so both give the same symbol.
    fast: Box<[u32; 1 << LOOKAHEAD]>,
}

/// Bits [`Huffman::fast`] resolves at once; nearly every code in real tables is this short, and
/// most AC coefficients fit in it with their code.
const LOOKAHEAD: u32 = 10;

/// An entry of [`Huffman::fast`]: the code's length in bits (0 when the lookahead does not
/// resolve it), its value, and for a code with its extra bits in the lookahead their total length
/// (else 0) and value.
#[derive(Clone, Copy)]
struct Fast(u32);

impl Fast {
    fn code_len(self) -> u32 {
        self.0 & 15
    }
    fn total_len(self) -> u32 {
        (self.0 >> 4) & 15
    }
    fn symbol(self) -> u8 {
        (self.0 >> 8) as u8
    }
    fn value(self) -> i32 {
        i32::from((self.0 >> 16) as u16 as i16)
    }
}

impl Huffman {
    pub(super) fn new(counts: &[u8], values: &[u8]) -> Result<Self, Error> {
        let mut h = Huffman { maxcode: [-1; 17], valptr: [0; 17], mincode: [0; 17], values: values.to_vec(), fast: Box::new([0; 1 << LOOKAHEAD]) };
        let mut code: i32 = 0;
        let mut k: i32 = 0;
        for (l, &n) in (1..=16usize).zip(counts) {
            let n = i32::from(n);
            if n > 0 {
                h.valptr[l] = k;
                h.mincode[l] = code;
                code += n;
                k += n;
                h.maxcode[l] = code - 1;
                if code > 1 << l {
                    return Err(err("Huffman table has too many codes"));
                }
            }
            code <<= 1;
        }
        // The codes are canonical (F.2.2.3): the codes of one length are consecutive and each
        // length's first code follows the last shorter one. So the next LOOKAHEAD bits begin with
        // the code of length l ≤ LOOKAHEAD exactly when they lie in its range below, which is
        // what `decode_long` finds; bits beginning with no such code keep entry 0.
        for l in 1..=LOOKAHEAD {
            let at = l as usize;
            let (Ok(first), Ok(last)) = (u32::try_from(h.mincode[at]), u32::try_from(h.maxcode[at])) else {
                continue;
            };
            let room = LOOKAHEAD - l;
            for code in first..=last {
                let index = usize::try_from(h.valptr[at] + (code - first) as i32).ok();
                let (Some(&v), Some(range)) =
                    (index.and_then(|i| h.values.get(i)), h.fast.get_mut((code << room) as usize..((code + 1) << room) as usize))
                else {
                    continue;
                };
                let s = u32::from(v & 15);
                for (bits, e) in (0u32..).zip(range) {
                    *e = l | u32::from(v) << 8;
                    if s > 0 && s <= room {
                        let extra = bits >> (room - s);
                        *e |= (l + s) << 4 | u32::from(extend(extra, s) as i16 as u16) << 16;
                    }
                }
            }
        }
        Ok(h)
    }

    /// The [`Huffman::fast`] entry of the next bits, which must hold at least [`LOOKAHEAD`].
    #[inline(always)]
    fn lookup(&self, bits: &Bits) -> Fast {
        Fast(self.fast[(bits.acc >> (64 - LOOKAHEAD)) as usize])
    }

    #[inline(always)]
    pub(super) fn decode(&self, bits: &mut Bits) -> Result<u8, Error> {
        bits.ensure(16);
        let e = self.lookup(bits);
        if e.code_len() != 0 {
            bits.consume(e.code_len());
            return Ok(e.symbol());
        }
        let (symbol, after) = self.decode_long(*bits);
        *bits = after;
        symbol
    }

    /// The next code the lookahead did not resolve, from the next 16 bits (which `bits` holds),
    /// code length by code length, as F.2.2.3 reads it a bit at a time: on a bad code the 16 bits
    /// are consumed. The reader is passed by value, so that the caller's stays in registers.
    #[cold]
    #[inline(never)]
    fn decode_long<'a>(&self, mut bits: Bits<'a>) -> (Result<u8, Error>, Bits<'a>) {
        for l in 1..=16u32 {
            let code = (bits.acc >> (64 - l)) as i32;
            if code <= self.maxcode[l as usize] {
                bits.consume(l);
                let idx = self.valptr[l as usize] + code - self.mincode[l as usize];
                let symbol = usize::try_from(idx).ok().and_then(|i| self.values.get(i)).copied().ok_or_else(|| err("bad Huffman code"));
                return (symbol, bits);
            }
        }
        bits.consume(16);
        (Err(err("bad Huffman code")), bits)
    }
}

/// Huffman bit reader (F.2.2.5).
#[derive(Clone, Copy)]
pub(super) struct Bits<'a> {
    pub(super) d: &'a [u8],
    pub(super) pos: usize,
    /// The `n` buffered bits, first bit in the top bit; the bits below them are zero.
    acc: u64,
    n: u32,
    /// How many of the `n` buffered bits (always the last ones) are zero padding supplied at
    /// a marker or the end of the data, not real entropy-coded bits. Once a read consumed padding
    /// it is more than `n`: see [`Bits::exhausted`].
    pad: u32,
}

/// Whether any of the eight bytes of `v` is `FF` (a marker or a stuffed byte follows it).
#[inline(always)]
fn has_ff(v: u64) -> bool {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let z = !v;
    (z.wrapping_sub(ONES) & !z & (ONES << 7)) != 0
}

impl<'a> Bits<'a> {
    pub(super) fn new(d: &'a [u8]) -> Self {
        Self::at(d, 0)
    }

    /// Reading `d` from byte `pos` on.
    pub(super) fn at(d: &'a [u8], pos: usize) -> Self {
        Bits { d, pos, acc: 0, n: 0, pad: 0 }
    }

    /// At least 56 bits buffered: whole bytes from the data, then zeros at a marker or the end.
    #[inline(always)]
    fn fill(&mut self) {
        // Eight bytes with no `FF` among them are all data: take as many as fit.
        if let Some(&chunk) = self.d.get(self.pos..).and_then(|r| r.first_chunk::<8>()) {
            let v = u64::from_be_bytes(chunk);
            if !has_ff(v) && self.n <= 56 {
                let take = (63 - self.n) / 8;
                self.acc |= (v >> (64 - 8 * take)) << (64 - self.n - 8 * take);
                self.pos += take as usize;
                self.n += 8 * take;
                return;
            }
        }
        *self = self.fill_bytes();
    }

    /// [`Bits::fill`] a byte at a time, by value (see [`Huffman::decode_long`]).
    #[cold]
    #[inline(never)]
    fn fill_bytes(mut self) -> Self {
        while self.n <= 56 {
            let v = match next_byte(self.d, &mut self.pos) {
                Some(v) => v,
                None => {
                    self.pad += 8;
                    0
                }
            };
            self.acc |= u64::from(v) << (56 - self.n);
            self.n += 8;
        }
        self
    }

    /// At least `k` (≤ 56) bits buffered.
    #[inline(always)]
    pub(super) fn ensure(&mut self, k: u32) {
        if self.n < k {
            self.fill();
        }
    }

    /// Drops the next `k` buffered bits.
    #[inline(always)]
    fn consume(&mut self, k: u32) {
        self.acc <<= k;
        self.n -= k;
    }

    /// Set once a read consumed padding: the scan's data ended before the scan did.
    pub(super) fn exhausted(&self) -> bool {
        self.n < self.pad
    }

    /// Whether whole bytes of entropy-coded data are left before the next marker: more than the
    /// padding (under 8 bits, F.1.2.3) that ends a scan or a restart interval.
    pub(super) fn data_left(&self) -> bool {
        if self.n.saturating_sub(self.pad) >= 8 {
            return true;
        }
        let mut p = self.pos;
        while self.d.get(p) == Some(&0xFF) {
            p += 1;
        }
        // A data byte, or a stuffed `FF 00` (fill bytes before a marker are not data).
        self.d.get(p).is_some_and(|&v| p == self.pos || v == 0x00)
    }

    /// The next `n` (≤ 16) bits.
    #[inline(always)]
    pub(super) fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.ensure(n);
        let v = (self.acc >> (64 - n)) as u32;
        self.consume(n);
        v
    }

    /// Past the next restart marker, with nothing buffered: a fresh start, including after an
    /// interval whose data ran out (the band decoder resumes there; [`decode`] stops at it).
    pub(super) fn restart(&mut self) {
        self.pos = skip_restart(self.d, self.pos).0;
        self.acc = 0;
        self.n = 0;
        self.pad = 0;
    }
}

/// `EXTEND` of F.2.2.1: the signed value of the `t`-bit magnitude `v`.
pub(super) fn extend(v: u32, t: u32) -> i32 {
    let v = v as i32;
    if t == 0 {
        0
    } else if v < 1 << (t - 1) {
        v - (1 << t) + 1
    } else {
        v
    }
}

/// Huffman sequential decoding (F.2.2).
pub(super) struct HuffmanScan<'a> {
    pub(super) bits: Bits<'a>,
    pub(super) tables: Vec<(&'a Huffman, &'a Huffman)>,
    pub(super) pred: [i32; 4],
    /// The zigzag indices of the AC coefficients the last block wrote, in order: the first
    /// `written` of them. A coded AC coefficient is never zero (`EXTEND` of a non-zero size), so
    /// in a block that was zero before, these are its non-zero AC coefficients, also when its
    /// decoding failed part way.
    pub(super) ac: [u8; 64],
    pub(super) written: usize,
}

impl HuffmanScan<'_> {
    /// [`HuffmanScan::ac`] of the last block.
    pub(super) fn written(&self) -> &[u8] {
        self.ac.get(..self.written).unwrap_or_default()
    }
}

impl ScanDecoder for HuffmanScan<'_> {
    fn restart(&mut self) {
        self.bits.restart();
        self.pred = [0; 4];
    }

    fn block(&mut self, sc: usize, blk: &mut [i32; 64]) -> Result<(), Error> {
        let &(dc, ac) = self.tables.get(sc).ok_or_else(|| err("bad scan component"))?;
        let pred = self.pred.get_mut(sc).ok_or_else(|| err("bad scan component"))?;
        // The reader in registers while the block decodes, back in `self` whatever the result.
        let mut bits = self.bits;
        let result = sequential_block(&mut bits, dc, ac, pred, (&mut self.ac, &mut self.written), blk);
        self.bits = bits;
        result
    }
}

/// [`HuffmanScan::block`] with its state apart: the reader `bits`, the scan component's tables
/// and DC predictor, and [`HuffmanScan::ac`] with its count, which are set also on an error.
#[inline(always)]
fn sequential_block(
    bits: &mut Bits,
    dc: &Huffman,
    ac: &Huffman,
    pred: &mut i32,
    (written, count): (&mut [u8; 64], &mut usize),
    blk: &mut [i32; 64],
) -> Result<(), Error> {
    let mut n = 0;
    let result = sequential_coefficients(bits, dc, ac, pred, written, &mut n, blk);
    *count = n;
    result
}

/// The coefficients of [`sequential_block`]; the zigzag indices of the AC ones go to `written`,
/// `n` of them.
#[inline(always)]
fn sequential_coefficients(
    bits: &mut Bits,
    dc: &Huffman,
    ac: &Huffman,
    pred: &mut i32,
    written: &mut [u8; 64],
    n: &mut usize,
    blk: &mut [i32; 64],
) -> Result<(), Error> {
    // A code and its extra bits are at most 16 + 15 bits.
    bits.ensure(31);
    let e = dc.lookup(bits);
    let diff = if e.total_len() != 0 && e.symbol() <= 15 {
        bits.consume(e.total_len());
        e.value()
    } else {
        let t = u32::from(dc.decode(bits)?);
        if t > 15 {
            return Err(err("bad DC difference category"));
        }
        extend(bits.get(t), t)
    };
    *pred = pred.wrapping_add(diff);
    blk[0] = *pred;
    let mut k = 1;
    while k < 64 {
        bits.ensure(31);
        let e = ac.lookup(bits);
        if e.total_len() != 0 {
            // A coefficient whose code and bits the lookahead holds.
            k += usize::from(e.symbol() >> 4);
            let Some(slot) = blk.get_mut(k) else {
                bits.consume(e.code_len());
                return Err(err("AC coefficient past the end of the block"));
            };
            bits.consume(e.total_len());
            *slot = e.value();
            // At most 63 AC coefficients: `n` stays below 64.
            written[*n & 63] = k as u8;
            *n += 1;
            k += 1;
            continue;
        }
        let rs = if e.code_len() != 0 {
            bits.consume(e.code_len());
            e.symbol()
        } else {
            let (rs, after) = ac.decode_long(*bits);
            *bits = after;
            rs?
        };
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
        *slot = extend(bits.get(s), s);
        written[*n & 63] = k as u8;
        *n += 1;
        k += 1;
    }
    if bits.exhausted() {
        return Err(err("entropy-coded data ends before the scan does"));
    }
    Ok(())
}

/// Huffman-coded progressive scan state (G.1.2). EOB runs span blocks in a scan.
pub(super) struct ProgressiveHuffmanScan<'a> {
    pub(super) bits: Bits<'a>,
    pub(super) tables: Vec<(&'a Huffman, &'a Huffman)>,
    pub(super) mode: ArithMode,
    pub(super) ss: usize,
    pub(super) se: usize,
    pub(super) al: u8,
    pub(super) pred: [i32; 4],
    pub(super) eob_run: usize,
}

impl ScanDecoder for ProgressiveHuffmanScan<'_> {
    fn restart(&mut self) {
        self.bits.restart();
        self.pred = [0; 4];
        self.eob_run = 0;
    }

    fn block(&mut self, sc: usize, blk: &mut [i32; 64]) -> Result<(), Error> {
        let &(dc, ac) = self.tables.get(sc).ok_or_else(|| err("bad scan component"))?;
        let p1 = 1i32.checked_shl(u32::from(self.al)).ok_or_else(|| err("bad successive approximation"))?;
        match self.mode {
            ArithMode::DcFirst => {
                let t = u32::from(dc.decode(&mut self.bits)?);
                if t > 15 {
                    return Err(err("bad DC difference category"));
                }
                let diff = extend(self.bits.get(t), t);
                let pred = self.pred.get_mut(sc).ok_or_else(|| err("bad scan component"))?;
                *pred = pred.wrapping_add(diff);
                blk[0] = pred.wrapping_mul(p1);
            }
            ArithMode::DcRefine => {
                if self.bits.get(1) != 0 {
                    blk[0] = if blk[0] < 0 { blk[0].wrapping_sub(p1) } else { blk[0].wrapping_add(p1) };
                }
            }
            ArithMode::AcFirst => {
                if self.eob_run != 0 {
                    self.eob_run -= 1;
                } else {
                    let mut k = self.ss;
                    while k <= self.se {
                        let rs = ac.decode(&mut self.bits)?;
                        let (r, s) = (usize::from(rs >> 4), u32::from(rs & 15));
                        if s == 0 {
                            if r == 15 {
                                k += 16;
                                continue;
                            }
                            self.eob_run = (1usize << r).saturating_add(self.bits.get(r as u32) as usize).saturating_sub(1);
                            break;
                        }
                        k = k.saturating_add(r);
                        if k > self.se {
                            return Err(err("AC coefficient past the end of the band"));
                        }
                        blk[k] = extend(self.bits.get(s), s).wrapping_mul(p1);
                        k += 1;
                    }
                }
            }
            ArithMode::AcRefine => {
                let mut k = self.ss;
                if self.eob_run == 0 {
                    while k <= self.se {
                        let rs = ac.decode(&mut self.bits)?;
                        let (mut r, s) = (usize::from(rs >> 4), rs & 15);
                        let mut new_value = 0;
                        if s == 0 {
                            if r != 15 {
                                self.eob_run = (1usize << r).saturating_add(self.bits.get(r as u32) as usize);
                                break;
                            }
                            r = 16;
                        } else {
                            if s != 1 {
                                return Err(err("bad AC refinement category"));
                            }
                            new_value = if self.bits.get(1) != 0 { p1 } else { -p1 };
                        }
                        while k <= self.se {
                            if blk[k] != 0 {
                                if self.bits.get(1) != 0 && (blk[k].unsigned_abs() & p1 as u32) == 0 {
                                    blk[k] = if blk[k] < 0 { blk[k].wrapping_sub(p1) } else { blk[k].wrapping_add(p1) };
                                }
                            } else if r == 0 {
                                break;
                            } else {
                                r -= 1;
                            }
                            k += 1;
                        }
                        if new_value != 0 {
                            if k > self.se {
                                return Err(err("AC refinement past the band"));
                            }
                            blk[k] = new_value;
                        }
                        k += 1;
                    }
                }
                if self.eob_run != 0 {
                    while k <= self.se {
                        if blk[k] != 0 && self.bits.get(1) != 0 && (blk[k].unsigned_abs() & p1 as u32) == 0 {
                            blk[k] = if blk[k] < 0 { blk[k].wrapping_sub(p1) } else { blk[k].wrapping_add(p1) };
                        }
                        k += 1;
                    }
                    self.eob_run -= 1;
                }
            }
            ArithMode::Sequential => return Err(err("invalid progressive scan mode")),
        }
        if self.bits.exhausted() {
            return Err(err("entropy-coded data ends before the scan does"));
        }
        Ok(())
    }
}
