//! The optimized baseline JPEG of [`encode_baseline`](super::encode_baseline), coded from rows
//! that arrive in order, with the image's symbols kept by the caller between the two passes.
//!
//! 1. [`RowEncoder`] codes each MCU row once its rows are in (colour conversion, DCT,
//!    quantization, the Huffman symbols with their extra bits), counts the symbols of each table
//!    and writes them to the caller's spill, 4 bytes a symbol, with a mark at the end of each
//!    restart band. With the `parallel` feature it can code several MCU rows at once, if asked.
//!    It also hashes the spill, so the writer can tell a spill that is not this image's.
//! 2. [`RowEncoder::finish`] makes the optimal tables from the counts; [`SpilledScan::writer`]
//!    writes the headers, and the [`ScanWriter`] it returns codes the spill, given back in pieces
//!    of any size, into the entropy-coded data, the restart markers and the end of the image.

use std::io::{self, Write};

use super::{
    Bits, ChromaSubsampling, EncodeError, Freq, Huff, Layout, Token, block_symbols, magnitude, optimal_table, token, valid_frame,
    validate_app_segments,
};

/// The spilled mark of the end of a restart band: a [`Token`] never sets bit 31.
const BAND_END: Token = 1 << 31;
/// The coded bytes a [`ScanWriter`] gathers before it writes them.
const OUT_CHUNK: usize = 1 << 16;
/// The spill's hash is `h ← h·K + t` over its tokens `t`, from `HASH_SEED`, in wrapping
/// arithmetic: so the hash of an MCU row's tokens, made where the row is coded, joins the hash of
/// the tokens before it as `h·Kᵐ + h_row` (`m` the row's tokens). `K` is odd, so changing any one
/// token always changes the hash. Not a defence against deliberate changes.
const HASH_K: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_SEED: u64 = 0x243F_6A88_85A3_08D3;

/// The options of a [`RowEncoder`]: those of [`encode_baseline`](super::encode_baseline), and how
/// many MCU rows it may code at once.
///
/// ```
/// let mut options = craft_jpeg::RowEncoderOptions::default();
/// options.quality = 85;
/// options.subsampling = craft_jpeg::ChromaSubsampling::S420;
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RowEncoderOptions {
    /// Quality, 1 to 100 (lower values are 1, higher 100), as for
    /// [`encode_baseline`](super::encode_baseline). Default 90.
    pub quality: u8,
    /// Chroma subsampling of RGB and RGBA images (gray has none). Default 4:4:4.
    pub subsampling: ChromaSubsampling,
    /// APP segments as `(marker, payload)` pairs, written as
    /// [`encode_baseline`](super::encode_baseline) writes them. Default none.
    pub app_segments: Vec<(u8, Vec<u8>)>,
    /// The most MCU rows to code at once, each on a thread of the Rayon pool that each push runs
    /// in (outside any pool, Rayon's global pool, which Rayon starts on first use), and no more
    /// than that pool has threads; `usize::MAX` means all of them. Default 1 (0 counts as 1): one
    /// MCU row at a time, on the calling thread. Above 1 it takes effect only with the `parallel`
    /// feature, and memory grows with it (see [`RowEncoder`]). The bytes are the same whatever it
    /// is.
    pub threads: usize,
}

impl Default for RowEncoderOptions {
    fn default() -> Self {
        RowEncoderOptions { quality: 90, subsampling: ChromaSubsampling::default(), app_segments: Vec::new(), threads: 1 }
    }
}

/// Encodes the optimized baseline JPEG that [`encode_baseline`](super::encode_baseline) makes
/// from the same samples and options, byte for byte, from rows given in order, without holding
/// the image.
///
/// The symbols of the image go to `spill`, a sink the caller owns (a file, or a `Vec<u8>`): 4
/// bytes for each Huffman symbol (at most 64 for each 8×8 block) and 4 bytes for each restart band
/// (at most one per MCU row). For photographs that is 6 to 8 times the size of the JPEG. At most it
/// is 4 bytes for each sample of each component of the image padded to whole MCUs (8 pixels, 16
/// where the chroma is halved), plus 4 per band: for an RGB image whose sides are multiples of 16,
/// up to 4 times its size at 4:4:4 and 2 times at 4:2:0, which noise at a high quality comes close
/// to; the padding makes it more for thin or tiny images. [`finish`](Self::finish) returns
/// the spill with the tables made from the counts; the caller gives it back to the [`ScanWriter`]
/// of [`SpilledScan::writer`], which codes it with those tables. The spill is valid only for that
/// [`SpilledScan`], in this process.
///
/// **Memory.** Besides the spill and the output, the encoder holds, for each MCU row it codes at
/// once (an MCU row is 8 pixel rows, 16 at 4:2:0), the row's colour planes, at most `24 × width +
/// 8` floats, and its symbols, 4 bytes each and at most 64 for each 8×8 block: up to 96 bytes for
/// each pixel of the width rounded up to whole MCUs, far less for photographs, in a vector that
/// can have room for twice as many. Between pushes it keeps the pixel rows that pushes gave for
/// MCU rows not yet coded, in a buffer no larger than the largest group of MCU rows it has coded
/// at once; rows a push gives for whole groups are coded from the caller's buffer without being
/// copied. Nothing it holds grows with the image's height.
///
/// It codes one MCU row at a time on the calling thread, also with the `parallel` feature (which
/// Cargo turns on for the whole build when any crate in it asks for `craft-jpeg/parallel`), unless
/// the feature is on and [`RowEncoderOptions::threads`] is above 1. Then it codes up to that many
/// MCU rows at once, on the Rayon pool each push runs in, and memory grows with them: for an RGB
/// image 16384 pixels wide at 4:4:4, an MCU row can take up to about 5 MB. Each encoder that runs
/// at the same time holds its own.
///
/// [`new`](Self::new) refuses what [`encode_baseline`](super::encode_baseline) refuses, with its
/// [`EncodeError`]; the other calls fail with an [`io::Error`].
///
/// ```
/// use craft_jpeg::{ChromaSubsampling, RowEncoder, RowEncoderOptions, encode_baseline};
///
/// let (width, height) = (40, 30);
/// let rgb: Vec<u8> = (0..width * height * 3).map(|i| (i * 7 % 251) as u8).collect();
/// let mut options = RowEncoderOptions::default();
/// options.subsampling = ChromaSubsampling::S420;
/// let mut encoder = RowEncoder::new(Vec::new(), width, height, 3, &options)?;
/// for row in rgb.chunks(width * 3) {
///     encoder.push_rows(row)?;
/// }
/// let (spill, scan) = encoder.finish()?;
/// let mut writer = scan.writer(Vec::new())?;
/// for piece in spill.chunks(4096) {
///     writer.push(piece)?;
/// }
/// let jpeg = writer.finish()?;
/// assert_eq!(jpeg, encode_baseline(&rgb, width, height, 3, 90, ChromaSubsampling::S420, &[])?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use = "call finish() to get the spill and the tables, then write the JPEG with them"]
pub struct RowEncoder<S> {
    spill: S,
    layout: Layout,
    app_segments: Vec<(u8, Vec<u8>)>,
    /// Pixel rows given so far.
    rows: usize,
    /// Rows given but not coded yet: the first rows of the group of MCU rows from `mcu_y` on.
    pending: Vec<u8>,
    /// The next MCU row to code, and the DC value of the last block of each component before it.
    mcu_y: usize,
    pred: [i32; 3],
    /// The symbols spilled so far, counted per table (DC luma, AC luma, DC chroma, AC chroma).
    freq: Box<[Freq; 4]>,
    /// The hash of the spill so far (see `HASH_K`).
    hash: u64,
    /// The most MCU rows to code at once (`RowEncoderOptions::threads`).
    threads: usize,
    /// Set while the spill is written: if a write fails, what the spill holds is unknown.
    failed: bool,
}

impl<S> std::fmt::Debug for RowEncoder<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowEncoder")
            .field("width", &self.layout.width)
            .field("height", &self.layout.height)
            .field("rows", &self.rows)
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

/// `HASH_K` to the power `e`.
fn hash_k_pow(mut e: usize) -> u64 {
    let (mut base, mut power) = (HASH_K, 1u64);
    while e > 0 {
        if e & 1 == 1 {
            power = power.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        e >>= 1;
    }
    power
}

/// The symbols of one MCU row, coded as if the DC prediction started there.
struct RowSymbols {
    /// The tokens, little-endian.
    bytes: Vec<u8>,
    /// The hash of the tokens from 0 (see `HASH_K`).
    hash: u64,
    freq: Box<[Freq; 4]>,
    /// For each component of the image, the byte offset of its first DC symbol in `bytes` and
    /// that block's DC value.
    first_dc: [Option<(usize, i32)>; 3],
    /// The DC value of each component's last block.
    last_dc: [i32; 3],
}

impl RowSymbols {
    fn new(layout: &Layout, mcu_y: usize, src: &[u8]) -> RowSymbols {
        let mut row = RowSymbols { bytes: Vec::new(), hash: 0, freq: Box::new([[0; 256]; 4]), first_dc: [None; 3], last_dc: [0; 3] };
        layout.mcu_row_blocks(mcu_y, src, |q, c| {
            if row.first_dc[c].is_none() {
                row.first_dc[c] = Some((row.bytes.len(), i32::from(q[0])));
            }
            let base = if c > 0 { 2 } else { 0 };
            block_symbols(q, &mut row.last_dc[c], |ac, s, bits, n| {
                let table = base + ac as usize;
                row.freq[table][s & 0xFF] += 1;
                let t = token(table, s, bits, n);
                row.hash = row.hash.wrapping_mul(HASH_K).wrapping_add(u64::from(t));
                row.bytes.extend_from_slice(&t.to_le_bytes());
            });
        });
        row
    }

    /// Continue the DC prediction of the MCU row before, which ended at `pred`: recode the first
    /// DC symbol of each component as the difference from it.
    fn chain_dc(&mut self, pred: [i32; 3]) {
        for (c, &first) in self.first_dc.iter().enumerate() {
            let Some((at, dc)) = first else { continue };
            let table = if c > 0 { 2 } else { 0 };
            let old = self.bytes[at] as usize;
            let (s, bits) = magnitude(dc - pred[c]);
            self.freq[table][old] -= 1;
            self.freq[table][s as usize] += 1;
            let (was, t) =
                (u32::from_le_bytes([self.bytes[at], self.bytes[at + 1], self.bytes[at + 2], self.bytes[at + 3]]), token(table, s as usize, bits, s));
            // the token's weight in the hash is K to the number of tokens after it
            let weight = hash_k_pow((self.bytes.len() - at) / 4 - 1);
            self.hash = self.hash.wrapping_add(u64::from(t).wrapping_sub(u64::from(was)).wrapping_mul(weight));
            self.bytes[at..at + 4].copy_from_slice(&t.to_le_bytes());
        }
    }

    /// Ends the MCU row's restart band.
    fn end_band(&mut self) {
        self.hash = self.hash.wrapping_mul(HASH_K).wrapping_add(u64::from(BAND_END));
        self.bytes.extend_from_slice(&BAND_END.to_le_bytes());
    }
}

impl<S: Write> RowEncoder<S> {
    /// An encoder for an image of `width × height` pixels of `channels` interleaved 8-bit samples
    /// (1 gray, 3 RGB, or 4 RGBA with alpha ignored). It refuses the dimensions and APP segments
    /// that [`encode_baseline`](super::encode_baseline) refuses.
    pub fn new(spill: S, width: usize, height: usize, channels: usize, options: &RowEncoderOptions) -> Result<Self, EncodeError> {
        if !valid_frame(width, height, channels) {
            return Err(EncodeError::InvalidInput(format!("{width}x{height}, {channels} channels")));
        }
        validate_app_segments(&options.app_segments)?;
        Ok(RowEncoder {
            spill,
            layout: Layout::new(width, height, channels, options.quality, options.subsampling),
            app_segments: options.app_segments.clone(),
            rows: 0,
            pending: Vec::new(),
            mcu_y: 0,
            pred: [0; 3],
            freq: Box::new([[0; 256]; 4]),
            hash: HASH_SEED,
            threads: options.threads,
            failed: false,
        })
    }

    /// Codes the next rows: `rows` holds whole pixel rows (`width × channels` bytes each), the
    /// rows after those of the pushes before. Any number of rows can come in each push.
    ///
    /// Fails with [`io::ErrorKind::InvalidInput`] on rows that are not whole or would go past the
    /// image's height (nothing is coded then), and with the spill's error if writing to it fails,
    /// after which the encoder refuses every call.
    pub fn push_rows(&mut self, rows: &[u8]) -> io::Result<()> {
        let at_once = self.rows_at_once();
        self.push_in_groups(rows, at_once)
    }

    /// The MCU rows to code at once in this push: 1, or with the `parallel` feature and
    /// `threads` above 1, that many but no more than the current Rayon pool has threads. A
    /// sequential encoder never calls Rayon, so it never starts its global pool.
    fn rows_at_once(&self) -> usize {
        #[cfg(feature = "parallel")]
        if self.threads > 1 {
            return self.threads.min(rayon::current_num_threads()).max(1);
        }
        1
    }

    /// `push_rows`, coding `at_once` MCU rows at a time (it may change from one push to the next).
    fn push_in_groups(&mut self, mut rows: &[u8], at_once: usize) -> io::Result<()> {
        self.check()?;
        let l = &self.layout;
        let row = l.width * l.channels;
        if !rows.len().is_multiple_of(row) || rows.len() / row > l.height - self.rows {
            return Err(invalid_input(format!(
                "{} bytes are not whole rows of {row} bytes within the image's {} rows, {} of them given",
                rows.len(),
                l.height,
                self.rows
            )));
        }
        self.rows += rows.len() / row;
        while self.mcu_y < self.layout.my {
            let l = &self.layout;
            let start = self.mcu_y * l.mcu_h();
            let group = (((self.mcu_y + at_once.max(1)) * l.mcu_h()).min(l.height) - start) * row;
            if self.pending.is_empty() {
                if rows.len() < group {
                    // room for the group at once: the rows held never take more
                    self.pending.reserve_exact(group);
                    self.pending.extend_from_slice(rows);
                    break;
                }
                let (now, rest) = rows.split_at(group);
                self.code(now)?;
                rows = rest;
                continue;
            }
            // rows held from earlier pushes, maybe of a larger group than this push codes
            let take = group.saturating_sub(self.pending.len()).min(rows.len());
            self.pending.reserve_exact(group.saturating_sub(self.pending.len()));
            self.pending.extend_from_slice(&rows[..take]);
            rows = &rows[take..];
            if self.pending.len() < group {
                break;
            }
            let held = std::mem::take(&mut self.pending);
            self.code(&held[..group])?;
            self.pending = held;
            self.pending.drain(..group);
        }
        Ok(())
    }

    /// Codes the group of MCU rows from `mcu_y` on whose pixel rows are `group`, and spills it.
    fn code(&mut self, group: &[u8]) -> io::Result<()> {
        let l = &self.layout;
        let first = self.mcu_y;
        let symbols = |(i, src): (usize, &[u8])| RowSymbols::new(l, first + i, src);
        let mcu_row = l.mcu_h() * l.width * l.channels;
        #[cfg(feature = "parallel")]
        let rows: Vec<RowSymbols> = if group.len() > mcu_row {
            use rayon::prelude::*;
            group.par_chunks(mcu_row).enumerate().map(symbols).collect()
        } else {
            group.chunks(mcu_row).enumerate().map(symbols).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<RowSymbols> = group.chunks(mcu_row).enumerate().map(symbols).collect();
        for mut row in rows {
            let (rows_per_band, my) = (self.layout.rows_per_band, self.layout.my);
            if !self.mcu_y.is_multiple_of(rows_per_band) {
                row.chain_dc(self.pred);
            }
            if (self.mcu_y + 1).is_multiple_of(rows_per_band) || self.mcu_y + 1 == my {
                row.end_band();
            }
            self.failed = true;
            self.spill.write_all(&row.bytes)?;
            self.failed = false;
            self.hash = self.hash.wrapping_mul(hash_k_pow(row.bytes.len() / 4)).wrapping_add(row.hash);
            for (t, f) in self.freq.iter_mut().zip(row.freq.iter()) {
                for (t, f) in t.iter_mut().zip(f) {
                    *t += f;
                }
            }
            self.pred = row.last_dc;
            self.mcu_y += 1;
        }
        Ok(())
    }

    fn check(&self) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("an earlier write to the JPEG spill failed"));
        }
        Ok(())
    }

    /// Ends the rows: flushes the spill and returns it with the tables made from the symbols'
    /// counts. Fails with [`io::ErrorKind::InvalidInput`] when rows are missing. On any error the
    /// encoder is used up and the spill is dropped with it (a file keeps what was written to it);
    /// to keep the sink whatever happens, give the encoder `&mut` it.
    pub fn finish(mut self) -> io::Result<(S, SpilledScan)> {
        self.check()?;
        if self.rows != self.layout.height {
            return Err(invalid_input(format!("{} of the image's {} rows were given", self.rows, self.layout.height)));
        }
        self.spill.flush()?;
        let symbols = self.freq.iter().flatten().sum();
        let scan = SpilledScan {
            tables: self.freq.each_ref().map(optimal_table),
            layout: self.layout,
            app_segments: self.app_segments,
            symbols,
            hash: self.hash,
        };
        Ok((self.spill, scan))
    }
}

/// A [`RowEncoder`]'s image whose symbols are in the spill: its frame and the optimal Huffman
/// tables of its symbols.
#[derive(Clone)]
pub struct SpilledScan {
    layout: Layout,
    /// DC luma, AC luma, DC chroma, AC chroma.
    tables: [([u8; 16], Vec<u8>); 4],
    app_segments: Vec<(u8, Vec<u8>)>,
    /// The symbols in the spill.
    symbols: u64,
    /// The hash of the spill (see `HASH_K`).
    hash: u64,
}

impl std::fmt::Debug for SpilledScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpilledScan")
            .field("width", &self.layout.width)
            .field("height", &self.layout.height)
            .field("bands", &self.layout.num_bands)
            .field("symbols", &self.symbols)
            .finish_non_exhaustive()
    }
}

impl SpilledScan {
    /// Writes the JPEG's headers to `out` and returns the writer of its entropy-coded data.
    pub fn writer<W: Write>(&self, mut out: W) -> io::Result<ScanWriter<W>> {
        let mut head = Vec::new();
        self.layout.headers(&mut head, &self.tables, &self.app_segments);
        out.write_all(&head)?;
        Ok(ScanWriter {
            out,
            huff: self.tables.each_ref().map(|(bits, vals)| Huff::new(bits, vals)),
            tables: if self.layout.gray { 2 } else { 4 },
            bands: self.layout.num_bands,
            band: 0,
            symbols: self.symbols,
            hash: HASH_SEED,
            expected_hash: self.hash,
            bits: Bits { out: Vec::with_capacity(OUT_CHUNK + 64), acc: 0, n: 0 },
            partial: Vec::with_capacity(4),
            failed: false,
        })
    }
}

/// Codes a [`RowEncoder`]'s spill into the JPEG's entropy-coded data and writes it to `out`. Give
/// it the spill from its start, in pieces of any size, with [`push`](Self::push) or as an
/// [`io::Write`] (`io::copy` from a file), then call [`finish`](Self::finish), which writes the end
/// of the image. Holds 64 KiB of coded bytes before it writes them.
///
/// **Call [`finish`](Self::finish).** A writer dropped without it leaves `out` with an incomplete
/// JPEG and reports no error: the end of the image and up to 64 KiB of coded bytes are never
/// written.
///
/// A spill that is not the one this writer's [`SpilledScan`] was made with fails with
/// [`io::ErrorKind::InvalidData`]: as soon as a symbol has no code in the tables or not its count
/// of extra bits, or a band or a symbol is too many, and else at [`finish`](Self::finish), when a
/// band or a symbol is missing or the spill's hash differs (the spill of another image, or a
/// changed one). The hash finds accidents, not deliberate changes. After any error (also of
/// `out`), every call fails: the output is incomplete.
#[must_use = "call finish() to write the end of the image; dropped, the JPEG is left incomplete"]
pub struct ScanWriter<W> {
    out: W,
    huff: [Huff; 4],
    /// The tables of the image: 2 for gray, else 4.
    tables: u32,
    bands: usize,
    /// The band being coded.
    band: usize,
    /// The symbols still to come.
    symbols: u64,
    /// The hash of the spill so far, and that of the spill the `SpilledScan` was made with.
    hash: u64,
    expected_hash: u64,
    bits: Bits,
    /// The bytes of a token that the end of a piece cut.
    partial: Vec<u8>,
    /// Set by an error: the output is then incomplete.
    failed: bool,
}

impl<W> std::fmt::Debug for ScanWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanWriter")
            .field("band", &self.band)
            .field("bands", &self.bands)
            .field("symbols_left", &self.symbols)
            .finish_non_exhaustive()
    }
}

impl<W: Write> ScanWriter<W> {
    /// Codes the next bytes of the spill.
    pub fn push(&mut self, mut spill: &[u8]) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("an earlier error stopped this JPEG scan"));
        }
        self.failed = true;
        if !self.partial.is_empty() {
            let take = spill.len().min(4 - self.partial.len());
            self.partial.extend_from_slice(&spill[..take]);
            spill = &spill[take..];
            if let Ok(t) = <[u8; 4]>::try_from(self.partial.as_slice()) {
                self.partial.clear();
                self.token(Token::from_le_bytes(t))?;
            }
        }
        let (tokens, rest) = spill.as_chunks::<4>();
        self.partial.extend_from_slice(rest);
        for &t in tokens {
            self.token(Token::from_le_bytes(t))?;
            if self.bits.out.len() >= OUT_CHUNK {
                self.out.write_all(&self.bits.out)?;
                self.bits.out.clear();
            }
        }
        self.failed = false;
        Ok(())
    }

    #[inline]
    fn token(&mut self, t: Token) -> io::Result<()> {
        self.hash = self.hash.wrapping_mul(HASH_K).wrapping_add(u64::from(t));
        if t == BAND_END {
            if self.band == self.bands {
                return Err(damaged("more restart bands than the image has"));
            }
            self.bits.flush_pad();
            if self.band + 1 < self.bands {
                self.bits.out.extend_from_slice(&[0xFF, 0xD0 + (self.band % 8) as u8]);
            }
            self.band += 1;
            return Ok(());
        }
        let (s, table, n, bits) = (t & 0xFF, (t >> 8) & 3, (t >> 10) & 0xF, (t >> 14) & 0xFFFF);
        let (code, len) = self.huff[table as usize].code[s as usize];
        if len == 0 || n != s & 0xF || table >= self.tables || t >> 30 != 0 || self.band == self.bands || self.symbols == 0 {
            return Err(damaged("a symbol the image does not have"));
        }
        self.symbols -= 1;
        self.bits.put(u32::from(code), u32::from(len));
        self.bits.put(bits, n);
        Ok(())
    }

    /// Ends the scan: writes the end of the image and returns `out`. Fails with
    /// [`io::ErrorKind::InvalidData`] when the spill ended early or is not this image's.
    pub fn finish(mut self) -> io::Result<W> {
        if self.failed {
            return Err(io::Error::other("an earlier error stopped this JPEG scan"));
        }
        if !self.partial.is_empty() || self.band != self.bands || self.symbols != 0 {
            return Err(damaged("the spill ends before the image"));
        }
        if self.hash != self.expected_hash {
            return Err(damaged("not the spill of this image (its hash differs)"));
        }
        self.bits.out.extend_from_slice(&[0xFF, 0xD9]);
        self.out.write_all(&self.bits.out)?;
        self.out.flush()?;
        Ok(self.out)
    }
}

impl<W: Write> Write for ScanWriter<W> {
    fn write(&mut self, spill: &[u8]) -> io::Result<usize> {
        self.push(spill)?;
        Ok(spill.len())
    }

    /// Writes the coded bytes held so far (not the bits of an unfinished byte) and flushes `out`.
    fn flush(&mut self) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("an earlier error stopped this JPEG scan"));
        }
        self.failed = true;
        self.out.write_all(&self.bits.out)?;
        self.bits.out.clear();
        self.out.flush()?;
        self.failed = false;
        Ok(())
    }
}

fn invalid_input(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, EncodeError::InvalidInput(message))
}

fn damaged(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("JPEG spill: {message}"))
}

#[cfg(test)]
mod tests;
