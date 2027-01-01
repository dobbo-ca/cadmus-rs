//! Otsu and Sauvola binarization (`binarize.go`).

use super::{Bitmap, check_cancel, check_shape};
use crate::par;
use crate::{Budget, Error, Limits};
use std::sync::atomic::AtomicBool;

/// The grayscale level maximising between-class variance, the standard Otsu criterion.
///
/// Enforces `limits.max_alloc` (the per-band histograms are charged), `limits.max_threads` (the
/// rows are counted in bands, one per thread) and the plane caps.
///
/// # Errors
///
/// `Error::PixelLimit` for a plane over the `limits` caps, `Error::Imaging` for an inconsistent
/// bitmap, `Error::Cancelled`, `Error::AllocLimit` over `max_alloc`, `Error::OutOfMemory` if the allocator refuses.
pub fn otsu_threshold(gray: &Bitmap, limits: &Limits, cancel: &AtomicBool) -> Result<u8, Error> {
    otsu_threshold_in(gray, &Budget::new(limits), cancel)
}

/// `otsu_threshold` on the call's own `budget`; the histogram is counted by one band of rows per
/// thread and the counts are added, so the result does not depend on the thread count.
pub(crate) fn otsu_threshold_in(
    gray: &Bitmap,
    budget: &Budget,
    cancel: &AtomicBool,
) -> Result<u8, Error> {
    check_shape(gray)?;
    budget.limits().check_plane(gray.width, gray.height)?;
    let hist_bytes = std::mem::size_of::<[usize; 256]>();
    let bands = par::band_count(budget, gray.width * gray.height, hist_bytes, hist_bytes);
    let rows = gray.height.div_ceil(bands).max(1);
    let mut parts = budget.buf(bands, [0usize; 256])?;
    par::for_each_chunk_mut(budget, cancel, &mut parts[..], 1, |b, part| {
        for y in b * rows..((b + 1) * rows).min(gray.height) {
            check_cancel(cancel)?;
            for x in 0..gray.width {
                part[0][usize::from(gray.at(x, y))] += 1;
            }
        }
        Ok(())
    })?;
    let mut hist = [0usize; 256];
    for part in parts.iter() {
        for (h, n) in hist.iter_mut().zip(part) {
            *h += n;
        }
    }
    let total = gray.width * gray.height;
    let mut sum = 0.0f64;
    for (i, n) in hist.iter().enumerate() {
        sum += (i * n) as f64;
    }

    let mut sum_b = 0.0f64;
    let mut w_b = 0usize;
    let mut best = 0.0f64;
    let mut threshold = 0u8;
    for t in 0..256 {
        w_b += hist[t];
        if w_b == 0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0 {
            break;
        }
        sum_b += (t * hist[t]) as f64;
        let m_b = sum_b / w_b as f64;
        let m_f = (sum - sum_b) / w_f as f64;
        let between = w_b as f64 * w_f as f64 * (m_b - m_f) * (m_b - m_f);
        if between > best {
            best = between;
            threshold = t as u8;
        }
    }
    Ok(threshold)
}

/// Binarizes `gray` at its Otsu threshold. In the result, 1 is foreground (ink): a pixel
/// darker than or equal to the threshold becomes 1.
///
/// Enforces `limits.max_alloc` (every bitmap this call holds is charged), `limits.max_threads` and
/// the plane caps (`max_pixels`, `max_width`, `max_height`).
///
/// # Errors
///
/// `Error::Imaging` for an inconsistent bitmap (the depth is not checked, as in Go: a depth-1
/// bitmap is read as 0/1 values), `Error::PixelLimit` over a
/// plane cap, `Error::AllocLimit` over `max_alloc`, `Error::OutOfMemory` if the allocator refuses,
/// `Error::Cancelled` if `cancel` is set (checked per row).
pub fn otsu(gray: &Bitmap, limits: &Limits, cancel: &AtomicBool) -> Result<Bitmap, Error> {
    otsu_in(gray, &Budget::new(limits), cancel)
}

/// `otsu` on the call's own `budget`.
pub(crate) fn otsu_in(
    gray: &Bitmap,
    budget: &Budget,
    cancel: &AtomicBool,
) -> Result<Bitmap, Error> {
    let t = otsu_threshold_in(gray, budget, cancel)?;
    let mut out = Bitmap::new_in(gray.width, gray.height, 1, budget)?;
    let stride = out.stride;
    par::for_each_row_mut(
        budget,
        cancel,
        gray.width * gray.height,
        &mut out.pix,
        stride,
        |y, row| {
            for x in 0..gray.width {
                if gray.at(x, y) <= t {
                    row[x >> 3] |= 0x80 >> (x & 7);
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// Binarizes `gray` against a threshold computed per pixel from the statistics of the window
/// around it, `t = m * (1 - k * (1 - s/128))`, where `m` and `s` are the mean and standard
/// deviation over that window. A pixel strictly darker than its own threshold becomes 1.
///
/// `window` is the edge length of the square window, rounded down to the nearest odd value; the
/// effective window must be at least 5 and no wider than the bitmap. Windows overhanging an edge
/// are filled by reflecting the image about that edge with the edge pixel duplicated. The mean is
/// truncated to a byte, the mean square rounded to an integer and the threshold truncated, as
/// Leptonica's `pixSauvolaBinarize` does, so the two agree pixel for pixel.
///
/// Enforces `limits.max_alloc` (every bitmap this call holds is charged), `limits.max_threads` and
/// the plane caps (`max_pixels`, `max_width`, `max_height`).
///
/// # Errors
///
/// `Error::Imaging` for an inconsistent bitmap or a window under 5 or wider than the bitmap (the
/// depth is not checked, as in Go: a depth-1 bitmap is read as 0/1 values), `Error::PixelLimit` over a plane cap, `Error::AllocLimit` over `max_alloc`,
/// `Error::OutOfMemory` if the allocator refuses, `Error::Cancelled` if `cancel` is set (checked
/// per row).
pub fn sauvola(
    gray: &Bitmap,
    window: usize,
    k: f64,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Bitmap, Error> {
    sauvola_in(gray, window, k, &Budget::new(limits), cancel)
}

/// `sauvola` on the call's own `budget`. The integral images are built by rows (each row's
/// running sums, in parallel) and then summed down the columns; the window pass is parallel by
/// rows. Every sum is an integer, so the result does not depend on the thread count.
pub(crate) fn sauvola_in(
    gray: &Bitmap,
    window: usize,
    k: f64,
    budget: &Budget,
    cancel: &AtomicBool,
) -> Result<Bitmap, Error> {
    check_shape(gray)?;
    let half = window.saturating_sub(1) / 2;
    if window < 1 || half < 2 || half + 1 > gray.width || half + 1 > gray.height {
        return Err(Error::Imaging(format!(
            "Sauvola window {window} invalid for a {}x{} bitmap",
            gray.width, gray.height
        )));
    }

    // Integral images over the reflected image, which is inset by `border` on every side.
    // Both are inclusive. The u32 sums wrap as Go's do, so the sum of a block of pixels read from
    // them is exact as long as it is below 2^32.
    let border = half + 1;
    let (pw, ph) = (gray.width + 2 * border, gray.height + 2 * border);
    budget.limits().check_plane(pw, ph)?;
    // Both are charged, with the row list below, before the first look at `cancel`, so that a
    // budget too small for them is reported even if `cancel` is set.
    let mut sums = budget.empty_buf(pw * ph)?;
    let mut squares = budget.empty_buf(pw * ph)?;
    {
        // Each row holds its own running sums for now.
        type Row<'a> = (&'a mut [u32], &'a mut [f64]);
        let _rows_hold = budget.hold(ph.saturating_mul(std::mem::size_of::<Row>()))?;
        sums.init(pw * ph, 0u32, cancel)?;
        squares.init(pw * ph, 0f64, cancel)?;
        let mut rows: Vec<Row> = sums.chunks_mut(pw).zip(squares.chunks_mut(pw)).collect();
        par::for_each_row_mut(budget, cancel, pw * ph, &mut rows, 1, |y, row| {
            let (rs_row, rq_row) = &mut row[0];
            let sy = mirror_index(y as isize - border as isize, gray.height);
            // The reflected row goes into `rs_row` first and is then summed in place.
            for x in (0..border).chain(border + gray.width..pw) {
                let sx = mirror_index(x as isize - border as isize, gray.width);
                rs_row[x] = u32::from(gray.at(sx, sy));
            }
            let inner = &mut rs_row[border..border + gray.width];
            if gray.depth == 8 {
                let line = &gray.pix[sy * gray.stride..][..gray.width];
                for (v, &p) in inner.iter_mut().zip(line) {
                    *v = u32::from(p);
                }
            } else {
                for (x, v) in inner.iter_mut().enumerate() {
                    *v = u32::from(gray.at(x, sy));
                }
            }
            // The square sum runs in an integer, whose additions are far quicker than f64 ones
            // and give the same value: it stays far below 2^53.
            let (mut rs, mut rq) = (0u32, 0i64);
            for (s, q) in rs_row.iter_mut().zip(rq_row.iter_mut()) {
                let v = *s;
                rs = rs.wrapping_add(v);
                rq += i64::from(v * v);
                *s = rs;
                *q = rq as f64;
            }
            Ok(())
        })?;
    }
    // Cell (x, y) is its row's running sum plus the cell above it. The sums are integers (the
    // f64 ones stay far below 2^53, so they are exact) and the u32 ones wrap, so the order of
    // the additions does not change a value.
    for y in 1..ph {
        check_cancel(cancel)?;
        let (above, cur) = sums.split_at_mut(y * pw);
        for (c, a) in cur[..pw].iter_mut().zip(&above[(y - 1) * pw..]) {
            *c = c.wrapping_add(*a);
        }
        let (above, cur) = squares.split_at_mut(y * pw);
        for (c, a) in cur[..pw].iter_mut().zip(&above[(y - 1) * pw..]) {
            *c += *a;
        }
    }

    // A window of side `incr` centred on pixel (x, y) spans reflected columns x+1..x+incr and
    // rows y+1..y+incr.
    let incr = 2 * half + 1;
    let area = incr * incr;
    let mean_norm = (1.0 / area as f64) as f32;
    let square_norm = 1.0 / area as f64;
    // The most window rows whose sum fits in a u32: all of them up to a window of 4103.
    let block = (u32::MAX as usize / (255 * incr)).clamp(1, incr);

    let mut out = Bitmap::new_in(gray.width, gray.height, 1, budget)?;
    let (sums, squares) = (&sums[..], &squares[..]);
    let stride = out.stride;
    par::for_each_row_mut(
        budget,
        cancel,
        gray.width * gray.height,
        &mut out.pix,
        stride,
        |y, row| {
            let (top, bot) = (y * pw, (y + incr) * pw);
            let (st, sb) = (&sums[top..top + pw], &sums[bot..bot + pw]);
            let (qt, qb) = (&squares[top..top + pw], &squares[bot..bot + pw]);
            // 64 pixels at a time through fixed buffers, so that the threshold loop has no
            // bounds or depth check and vectorizes.
            for (c, packed) in row[..gray.width.div_ceil(8)].chunks_mut(8).enumerate() {
                let x0 = c * 64;
                let n = (gray.width - x0).min(64);
                let mut px = [0u8; 64];
                if gray.depth == 8 {
                    px[..n].copy_from_slice(&gray.pix[y * gray.stride + x0..][..n]);
                } else {
                    for (i, p) in px[..n].iter_mut().enumerate() {
                        *p = gray.at(x0 + i, y);
                    }
                }
                // The window's corners: left and right columns of its top and bottom rows.
                let (tl, tr) = (&st[x0..][..n], &st[x0 + incr..][..n]);
                let (bl, br) = (&sb[x0..][..n], &sb[x0 + incr..][..n]);
                let (ql, qr) = (&qt[x0..][..n], &qt[x0 + incr..][..n]);
                let (rl, rr) = (&qb[x0..][..n], &qb[x0 + incr..][..n]);
                let mut window = [0f32; 64];
                if block == incr {
                    for i in 0..n {
                        window[i] = br[i]
                            .wrapping_sub(bl[i])
                            .wrapping_sub(tr[i])
                            .wrapping_add(tl[i]) as f32;
                    }
                } else {
                    // Go and Leptonica let the sum of such a window wrap.
                    for (x, w) in (x0..).zip(&mut window[..n]) {
                        let sum: u64 = (y..y + incr)
                            .step_by(block)
                            .map(|a| {
                                let (a, b) = (a * pw, (a + block).min(y + incr) * pw);
                                u64::from(
                                    sums[b + x + incr]
                                        .wrapping_sub(sums[b + x])
                                        .wrapping_sub(sums[a + x + incr])
                                        .wrapping_add(sums[a + x]),
                                )
                            })
                            .sum();
                        *w = sum as f32;
                    }
                }
                let mut ink = [0u8; 64];
                for i in 0..n {
                    let square = rr[i] - rl[i] - qr[i] + ql[i];

                    let mean = i32::from((window[i] * mean_norm) as u8);
                    // A mean square of bytes: far inside i32.
                    let mean_square = ((square_norm * square) + 0.5) as i32;
                    // The two are quantised independently, so guard the subtraction.
                    let variance = (mean_square - mean * mean).max(0);
                    // The f32 square root of an integer this small is the f64 root rounded to
                    // f32, which is what Leptonica computes, at twice the lanes.
                    let sd = f64::from((variance as f32).sqrt());

                    let t = f64::from(mean) * (1.0 - k * (1.0 - sd / 128.0));
                    // `pixel < go_int(t)`, without the conversion: false for a NaN and for a
                    // `t` outside the int64 range.
                    ink[i] = u8::from((t >= f64::from(px[i]) + 1.0) & (t < (1u64 << 63) as f64));
                }
                for (byte, eight) in packed.iter_mut().zip(ink.as_chunks::<8>().0) {
                    // Bit 0 of byte i of the word goes to bit 7 - i of the result.
                    let v = u64::from_le_bytes(*eight);
                    *byte |= (v.wrapping_mul(0x8040_2010_0804_0201) >> 56) as u8;
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// Maps `t` into `[0, n)` by reflecting about the edges with the edge element duplicated: -1 and
/// 0 both give 0, `n-1` and `n` both give `n-1`.
fn mirror_index(t: isize, n: usize) -> usize {
    let n = n as isize;
    (if t < 0 {
        -1 - t
    } else if t >= n {
        2 * n - 1 - t
    } else {
        t
    }) as usize
}
