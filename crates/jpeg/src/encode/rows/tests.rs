use super::*;
use crate::encode::encode_baseline;
use craft_testkit::hostile::{HammerConfig, hammer};

/// Samples with a gradient down the image (so DC values change from one MCU row to the next) and
/// noise (so blocks have many symbols).
fn image(w: usize, h: usize, ch: usize) -> Vec<u8> {
    let mut seed = 0x89ab_cdefu32;
    (0..w * h * ch)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let (x, y) = (i / ch % w, i / ch / w);
            ((x * 3 + y * 5) as u8).wrapping_add(seed as u8 & 0x3F)
        })
        .collect()
}

fn options(quality: u8, subsampling: ChromaSubsampling) -> RowEncoderOptions {
    RowEncoderOptions { quality, subsampling, ..RowEncoderOptions::default() }
}

/// How the rows and the spill go in: pushes of `pushes` rows in turn (0 is an empty push), each
/// coding the next of `at_once` MCU rows together, and the spill given back in pieces of `piece`
/// bytes.
struct Feed<'a> {
    at_once: &'a [usize],
    pushes: &'a [usize],
    piece: usize,
}

fn encode_rows(src: &[u8], w: usize, h: usize, ch: usize, q: u8, sub: ChromaSubsampling, feed: &Feed<'_>) -> Vec<u8> {
    let options = RowEncoderOptions { app_segments: vec![(0xE1, b"Exif\0\0".to_vec())], ..options(q, sub) };
    let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options).unwrap();
    let row = w * ch;
    let (mut y, mut k) = (0, 0);
    while y < h {
        let n = feed.pushes[k % feed.pushes.len()].min(h - y);
        encoder.push_in_groups(&src[y * row..(y + n) * row], feed.at_once[k % feed.at_once.len()]).unwrap();
        (y, k) = (y + n, k + 1);
    }
    let (spill, scan) = encoder.finish().unwrap();
    let mut writer = scan.writer(Vec::new()).unwrap();
    for piece in spill.chunks(feed.piece) {
        writer.push(piece).unwrap();
    }
    writer.finish().unwrap()
}

#[test]
fn any_pushes_and_spill_pieces_give_the_bytes_of_encode_baseline() {
    // Odd sizes, one row and one column; 2049 rows make restart bands of two MCU rows at 4:2:0
    // and of four at 4:4:4. Pushes of one row, of the whole image and of mixed sizes cross the
    // MCU rows and the groups coded at once at every offset; the groups change size from one push
    // to the next, as when pushes run in pools of different sizes. A run with a divisor keeps every
    // divisor-th case, and always the mixed pushes at 2049 rows, so that it still chains DC across
    // the MCU rows of a band in every form; the quality and the pieces go round the cases it runs.
    let divisor = craft_testkit::hostile::divisor();
    let (mut case, mut run) = (0usize, 0usize);
    for (w, h) in [(1, 1), (1, 40), (40, 1), (17, 31), (33, 65), (19, 2049)] {
        for ch in [1, 3, 4] {
            let src = image(w, h, ch);
            let subs: &[ChromaSubsampling] =
                if ch == 1 { &[ChromaSubsampling::S444] } else { &[ChromaSubsampling::S444, ChromaSubsampling::S422, ChromaSubsampling::S420] };
            for &sub in subs {
                let feeds = [(&[1][..], &[usize::MAX][..]), (&[2][..], &[1][..]), (&[3, 1, 2, 3][..], &[0, 3, 5, 16, 7][..])];
                for (k, (at_once, pushes)) in feeds.into_iter().enumerate() {
                    case += 1;
                    let always = h == 2049 && k == 2;
                    if !always && !case.is_multiple_of(divisor) {
                        continue;
                    }
                    run += 1;
                    let q = [1, 50, 90, 100][run % 4];
                    let feed = Feed { at_once, pushes, piece: [1, 7, 4096][run % 3] };
                    let expected = encode_baseline(&src, w, h, ch, q, sub, &[(0xE1, b"Exif\0\0".to_vec())]).unwrap();
                    let actual = encode_rows(&src, w, h, ch, q, sub, &feed);
                    assert!(
                        actual == expected,
                        "{w}x{h} channels={ch} {sub:?} quality={q} at_once={at_once:?} pushes={pushes:?} pieces of {}",
                        feed.piece
                    );
                }
            }
        }
    }
}

#[test]
fn the_encoder_holds_only_the_rows_of_the_group_it_has_not_coded() {
    let (w, h, ch) = (21, 300, 3);
    let src = image(w, h, ch);
    let row = w * ch;
    for (sub, mcu_h) in [(ChromaSubsampling::S444, 8), (ChromaSubsampling::S420, 16)] {
        let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options(75, sub)).unwrap();
        let (mut y, mut k) = (0, 0);
        while y < h {
            // one row at a time to start: a buffer that doubled as it grew would pass the group
            let n = [1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 40, 2][k % 12].min(h - y);
            encoder.push_in_groups(&src[y * row..(y + n) * row], 3).unwrap();
            (y, k) = (y + n, k + 1);
            let pending = encoder.pending.len() / row;
            assert!(pending < 3 * mcu_h || y == h, "{sub:?}: {pending} rows held after {y}");
            let room = encoder.pending.capacity() / row;
            assert!(room <= 3 * mcu_h, "{sub:?}: room for {room} rows after {y}, more than the group");
            assert_eq!((encoder.mcu_y * mcu_h).min(h) + pending, y, "{sub:?}: every row before the held ones is coded");
        }
    }
}

#[test]
fn a_refused_push_leaves_the_encoder_as_it_was() {
    let (w, h, ch) = (13, 20, 3);
    let src = image(w, h, ch);
    let row = w * ch;
    let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options(90, ChromaSubsampling::S420)).unwrap();
    encoder.push_rows(&src[..5 * row]).unwrap();
    let part_of_a_row = &src[5 * row..5 * row + 4];
    let one_row_too_many = [&src[5 * row..], &src[..row]].concat();
    for refused in [part_of_a_row, &one_row_too_many] {
        let error = encoder.push_rows(refused).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(encoder.finish_rows_then_write(&src[5 * row..]), encode_baseline(&src, w, h, ch, 90, ChromaSubsampling::S420, &[]).unwrap());
}

#[test]
fn a_jpeg_larger_than_the_writers_buffer_gives_the_bytes_of_encode_baseline() {
    // noise at quality 100 makes a JPEG of several times OUT_CHUNK, so the writer writes it out
    // in chunks
    let (w, h, ch) = (256, 256, 3);
    let src = image(w, h, ch);
    let expected = encode_baseline(&src, w, h, ch, 100, ChromaSubsampling::S444, &[]).unwrap();
    assert!(expected.len() > 2 * OUT_CHUNK, "the JPEG takes {} bytes: too few to fill the writer's buffer twice", expected.len());
    let feed = Feed { at_once: &[2], pushes: &[7], piece: 4096 };
    let options = options(100, ChromaSubsampling::S444);
    let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options).unwrap();
    for (k, rows) in src.chunks(feed.pushes[0] * w * ch).enumerate() {
        encoder.push_in_groups(rows, feed.at_once[k % feed.at_once.len()]).unwrap();
    }
    let (spill, scan) = encoder.finish().unwrap();
    let mut writer = scan.writer(Vec::new()).unwrap();
    for piece in spill.chunks(feed.piece) {
        writer.push(piece).unwrap();
    }
    assert!(writer.finish().unwrap() == expected);
}

#[test]
fn finishing_with_rows_missing_is_refused() {
    let (w, h, ch) = (16, 40, 3);
    let src = image(w, h, ch);
    let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options(90, ChromaSubsampling::S420)).unwrap();
    encoder.push_rows(&src[..(h - 1) * w * ch]).unwrap();
    assert_eq!(encoder.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

/// A sink that takes `room` bytes, then fails.
struct Full {
    room: usize,
}

impl Write for Full {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.room == 0 {
            return Err(io::Error::other("full"));
        }
        let n = buf.len().min(self.room);
        self.room -= n;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn after_a_failed_spill_write_the_encoder_gives_no_jpeg() {
    let (w, h, ch) = (16, 64, 1);
    let src = image(w, h, ch);
    let mut encoder = RowEncoder::new(Full { room: 100 }, w, h, ch, &options(90, ChromaSubsampling::S444)).unwrap();
    assert!(encoder.push_rows(&src[..32 * w]).is_err());
    encoder.spill.room = usize::MAX;
    assert!(encoder.push_rows(&src[32 * w..]).is_err());
    assert!(encoder.finish().is_err());
}

#[test]
fn after_a_failed_output_write_the_scan_writer_gives_no_jpeg() {
    let (w, h, ch) = (40, 40, 3);
    let src = image(w, h, ch);
    let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options(90, ChromaSubsampling::S444)).unwrap();
    encoder.push_rows(&src).unwrap();
    let (spill, scan) = encoder.finish().unwrap();
    let head = scan.writer(Vec::new()).unwrap().out.len();
    let mut writer = scan.writer(Full { room: head + 10 }).unwrap();
    let (first, rest) = spill.split_at(spill.len() / 8 * 4);
    writer.push(first).unwrap();
    assert!(writer.flush().is_err());
    writer.out.room = usize::MAX;
    assert!(writer.push(rest).is_err());
    assert!(writer.flush().is_err());
    assert!(writer.finish().is_err());
}

#[test]
fn a_damaged_spill_never_panics_and_always_fails() {
    let (w, h, ch) = (24, 40, 3);
    let src = image(w, h, ch);
    let mut encoder = RowEncoder::new(Vec::new(), w, h, ch, &options(80, ChromaSubsampling::S422)).unwrap();
    encoder.push_rows(&src).unwrap();
    let (spill, scan) = encoder.finish().unwrap();
    let seed = spill.clone();
    hammer(&HammerConfig::new("JPEG spill", 2000), &spill, move |damaged| {
        let result = scan.writer(Vec::new()).and_then(|mut writer| {
            writer.push(damaged)?;
            writer.finish()
        });
        if damaged != seed.as_slice() {
            assert!(result.is_err(), "a spill of {} bytes changed from one of {} gave a JPEG", damaged.len(), seed.len());
        }
    });
}

/// The spill and the scan of a gray image.
fn spill_of(src: &[u8], w: usize, h: usize, quality: u8) -> (Vec<u8>, SpilledScan) {
    let mut encoder = RowEncoder::new(Vec::new(), w, h, 1, &options(quality, ChromaSubsampling::S444)).unwrap();
    encoder.push_rows(src).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn a_spill_with_the_symbol_counts_of_the_image_but_not_its_symbols_fails() {
    let (w, h) = (16, 16);
    // At quality 100 every 8×8 block of a flat gray image has only a DC coefficient, and gray 100
    // and 101 have the same DC magnitude category: their spills have the same symbol counts and
    // differ only in extra bits, so the tables are the same.
    let (_, scan_100) = spill_of(&[100; 256], w, h, 100);
    let (spill_101, _) = spill_of(&[101; 256], w, h, 100);
    // The two MCU rows of a 16×16 image are two restart bands: given in the other order, they
    // are the symbols of the image with its halves swapped.
    let src: Vec<u8> = (0..256).map(|i| if i < 128 { 40 } else { 200 }).collect();
    let (spill, scan) = spill_of(&src, w, h, 90);
    let first_band = spill.as_chunks::<4>().0.iter().position(|t| u32::from_le_bytes(*t) == BAND_END).unwrap() * 4 + 4;
    let swapped = [&spill[first_band..], &spill[..first_band]].concat();
    for (what, scan, spill) in [("another image's", &scan_100, &spill_101), ("a reordered", &scan, &swapped)] {
        let mut writer = scan.writer(Vec::new()).unwrap();
        writer.push(spill).unwrap();
        let error = writer.finish().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{what} spill");
    }
}

/// Encodes `src` from pushes of one pixel row, each in `pools[k % pools.len()]`, and returns the
/// JPEG and the most pixel rows the encoder held between pushes.
#[cfg(feature = "parallel")]
fn encode_in_pools(pools: &[&rayon::ThreadPool], src: &[u8], w: usize, h: usize, options: &RowEncoderOptions) -> (Vec<u8>, usize) {
    let mut encoder = RowEncoder::new(Vec::new(), w, h, 3, options).unwrap();
    let mut held = 0;
    for (k, row) in src.chunks(w * 3).enumerate() {
        pools[k % pools.len()].install(|| encoder.push_rows(row)).unwrap();
        held = held.max(encoder.pending.len() / (w * 3));
    }
    (encoder.finish_rows_then_write(&[]), held)
}

#[cfg(feature = "parallel")]
fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}

#[cfg(feature = "parallel")]
#[test]
fn with_the_parallel_feature_an_encoder_is_sequential_unless_asked() {
    let (w, h) = (24, 200);
    let src = image(w, h, 3);
    let four = pool(4);
    let options = options(90, ChromaSubsampling::S420);
    let (jpeg, held) = encode_in_pools(&[&four], &src, w, h, &options);
    assert!(held < 16, "an encoder with the default options held {held} rows: more than one MCU row");
    assert_eq!(jpeg, encode_baseline(&src, w, h, 3, 90, ChromaSubsampling::S420, &[]).unwrap());
}

#[cfg(feature = "parallel")]
#[test]
fn threads_code_as_many_mcu_rows_at_once_as_the_pool_of_each_push_has_and_give_the_same_bytes() {
    let (w, h) = (24, 200);
    let src = image(w, h, 3);
    let (one, three) = (pool(1), pool(3));
    let expected = encode_baseline(&src, w, h, 3, 90, ChromaSubsampling::S420, &[]).unwrap();
    for threads in [2, 5, usize::MAX] {
        let options = RowEncoderOptions { threads, ..options(90, ChromaSubsampling::S420) };
        // a group of `at_once` MCU rows holds up to `at_once` MCU rows less one pixel row; a push in
        // the pool of one thread codes the whole MCU rows held for a larger group
        let at_once = threads.min(3);
        for (pools, most, least) in [(&[&one][..], 1, 0), (&[&three][..], at_once, at_once - 1), (&[&three, &one, &three][..], at_once, 0)] {
            let (jpeg, held) = encode_in_pools(pools, &src, w, h, &options);
            assert!(held < most * 16, "threads={threads}: {held} rows held, more than {most} MCU rows");
            assert!(held >= least * 16, "threads={threads}: {held} rows held, fewer than {least} MCU rows");
            assert!(jpeg == expected, "threads={threads}, pools of {:?} threads", pools.iter().map(|p| p.current_num_threads()).collect::<Vec<_>>());
        }
    }
}

impl RowEncoder<Vec<u8>> {
    /// Push the rest of the rows, finish, and code the spill.
    fn finish_rows_then_write(mut self, rows: &[u8]) -> Vec<u8> {
        self.push_rows(rows).unwrap();
        let (spill, scan) = self.finish().unwrap();
        let mut writer = scan.writer(Vec::new()).unwrap();
        writer.push(&spill).unwrap();
        writer.finish().unwrap()
    }
}
