//! Page-level OCR: find the text lines of a page, crop each one and recognize it.
//!
//! Lines are clusters of the connected components of the Otsu binarization, so the rules of a
//! form do not join them as they would in a projection profile. Skew is taken out by shearing
//! each crop column by column; the network sees the original gray.

use crate::imaging::{
    Bitmap, Component, Point, Rect, check_cancel, conn_comp, need_depth, otsu, skew_angle,
};
use crate::recog::{Line, Recognizer, Word, Workspace};
use crate::{Budget, Error, Limits};
use std::sync::atomic::AtomicBool;

/// Pixels added around a line's ink.
const PAD: isize = 4;
/// Taller components are tables, photos or page edges, not text.
const MAX_HEIGHT: usize = 150;
/// Shorter components do not count towards the text height.
const MIN_HEIGHT: usize = 8;
/// The generator state each line is read from, so that a page always reads the same.
const SEED: u64 = 1;

impl Recognizer {
    /// The text lines of a page (8bpp grey), top to bottom, with boxes in page pixels and
    /// confidences from 0 to 100. A blank page gives an empty vec. Skew up to 5 degrees is
    /// corrected. Columns side by side are read as one line.
    ///
    /// Every line is read from the same state of the recognizer's random generator, which is
    /// shared: give each worker thread its own `Recognizer`.
    ///
    /// Enforces `limits.max_alloc` (the peak of the whole call, the result included),
    /// `limits.max_threads` and the plane caps.
    ///
    /// # Errors
    ///
    /// `Error::Imaging` for a bitmap that is not 8bpp or is inconsistent, `Error::PixelLimit` and
    /// `Error::AllocLimit` from `limits`, `Error::Cancelled`, else `Error::Recog` for a model
    /// that does not fit, `Error::OutOfMemory` if the allocator refuses.
    pub fn recognize_page(
        &self,
        page: &Bitmap,
        limits: &Limits,
        cancel: &AtomicBool,
    ) -> Result<Vec<Line>, Error> {
        need_depth(page, 8, "recognize_page")?;
        limits.check_plane(page.width, page.height)?;
        check_cancel(cancel)?;
        let mut lines = Vec::new();
        if page.width == 0 || page.height == 0 {
            return Ok(lines);
        }
        let budget = Budget::new(limits);
        let bin = otsu(page, limits, cancel)?;
        budget.charge(bin.pix.len())?;
        let comps = conn_comp(&bin, 8, &left(&budget), cancel)?;
        let comps_bytes = comps.capacity() * size_of::<Component>();
        budget.charge(comps_bytes)?;
        // The skew search holds 8 bytes per ink pixel, and a mostly dark page has no text
        // lines to measure.
        let ink: usize = comps.iter().map(|c| c.pixels).sum();
        let tan = if ink <= page.width * page.height / 4 {
            skew_angle(&bin, &left(&budget), cancel)?.tan()
        } else {
            0.0
        };
        bin.free_in(&budget);

        let xc = page.width as f64 / 2.0;
        let bands = find_lines(&comps, tan, xc, &budget)?;
        drop(comps);
        budget.release(comps_bytes);

        let (w, h) = (page.width as isize, page.height as isize);
        // How far the skew moves a row at the page's edges.
        let m = (tan.abs() * xc).ceil() as isize;
        let mut ws = Workspace::default();
        for band in bands {
            let rect = Rect::new(
                (band.min.x - PAD).max(0),
                (band.min.y - PAD).max(-m),
                (band.max.x + PAD).min(w),
                (band.max.y + PAD).min(h + m),
            );
            // Too narrow for the network once scaled to its input height.
            let scaled = (rect.dx() as usize).saturating_mul(self.net.input_height);
            if scaled < (self.net.x_scale + 1).saturating_mul(rect.dy() as usize) {
                continue;
            }
            let ws_hold = budget.hold(ws.bytes())?;
            let img = crop(page, rect, tan, &budget, cancel)?;
            drop(ws_hold);
            let mut line = Line {
                text: String::new(),
                words: Vec::new(),
                bounds: Rect::default(),
                confidence: 0.0,
            };
            self.net.rand.set_seed(SEED);
            self.recognize_into(&mut ws, &img, &mut line, &left(&budget), cancel)?;
            img.free_in(&budget);
            if line.words.is_empty() {
                continue;
            }
            // From the crop's coordinates to the page's.
            let place = |b: Rect| {
                let x0 = (rect.min.x + b.min.x).clamp(rect.min.x, rect.max.x - 1);
                let x1 = (rect.min.x + b.max.x).clamp(x0 + 1, rect.max.x);
                let (l, r) = (shift(x0, tan, xc), shift(x1 - 1, tan, xc));
                Rect::new(
                    x0,
                    (rect.min.y + l.min(r)).clamp(0, h),
                    x1,
                    (rect.max.y + l.max(r)).clamp(0, h),
                )
            };
            line.bounds = place(line.bounds);
            for word in &mut line.words {
                word.bounds = place(word.bounds);
            }
            let _ws_hold = budget.hold(ws.bytes())?;
            let strings: usize = line.words.iter().map(|w| w.text.capacity()).sum();
            budget.charge(
                line.text.capacity() + strings + line.words.capacity() * size_of::<Word>(),
            )?;
            budget.push(&mut lines, line)?;
        }
        Ok(lines)
    }
}

/// `limits` less what `budget` holds: what a call inside the page's may use.
fn left(budget: &Budget) -> Limits {
    Limits {
        max_alloc: budget.limits().max_alloc.saturating_sub(budget.used()),
        ..budget.limits().clone()
    }
}

/// How many rows lower than the page's centre column a skewed line is at column `x`.
fn shift(x: isize, tan: f64, xc: f64) -> isize {
    // `round`, not `floor`: the sweep's "0 degrees" may be a tiny negative value.
    ((x as f64 - xc) * tan).round() as isize
}

fn union(a: Rect, b: Rect) -> Rect {
    Rect {
        min: Point {
            x: a.min.x.min(b.min.x),
            y: a.min.y.min(b.min.y),
        },
        max: Point {
            x: a.max.x.max(b.max.x),
            y: a.max.y.max(b.max.y),
        },
    }
}

/// Line boxes (ink, not padded) in skew-corrected rows, top to bottom. The boxes stay charged
/// to `budget`.
fn find_lines(comps: &[Component], tan: f64, xc: f64, budget: &Budget) -> Result<Vec<Rect>, Error> {
    // A text-like component's box, moved to skew-corrected rows.
    let text = |c: &Component| {
        let b = c.bounds;
        let (w, h) = (b.dx() as usize, b.dy() as usize);
        let tall = h > MAX_HEIGHT;
        let rule = !tall && w > h * 20;
        let field_box = !tall && w > h * 3 && c.pixels.saturating_mul(10) < w.saturating_mul(h);
        if tall || rule || field_box {
            return None;
        }
        let off = shift((b.min.x + b.max.x) / 2, tan, xc);
        Some(Rect::new(b.min.x, b.min.y - off, b.max.x, b.max.y - off))
    };

    // The text height: the median of the components that are not dots or noise.
    let mut heights = [0usize; MAX_HEIGHT + 1];
    for r in comps.iter().filter_map(text) {
        if r.dy() as usize >= MIN_HEIGHT {
            heights[r.dy() as usize] += 1;
        }
    }
    let total: usize = heights.iter().sum();
    if total == 0 {
        return Ok(Vec::new());
    }
    let mut seen = 0;
    let median = heights
        .iter()
        .position(|&n| {
            seen += n;
            seen * 2 >= total
        })
        .unwrap_or(MIN_HEIGHT);
    let is_core = |r: &Rect| r.dy() as usize * 2 >= median;

    let mut core = Vec::new();
    for r in comps.iter().filter_map(text).filter(is_core) {
        budget.push(&mut core, r)?;
    }
    core.sort_unstable_by_key(|r: &Rect| (r.min.y + r.max.y, r.min.x));

    // Cluster by centre. The threshold follows the height, so headings work.
    let mut bands: Vec<Rect> = Vec::new();
    let (mut centres, mut tall, mut n) = (0f64, 0f64, 0f64);
    for &r in &core {
        let (c, h) = ((r.min.y + r.max.y) as f64 / 2.0, r.dy() as f64);
        match bands.last_mut() {
            Some(b) if (c - centres / n).abs() <= 0.4 * h.max(tall / n) => {
                *b = union(*b, r);
                (centres, tall, n) = (centres + c, tall + h, n + 1.0);
            }
            _ => {
                budget.push(&mut bands, r)?;
                (centres, tall, n) = (c, h, 1.0);
            }
        }
    }
    let core_bytes = core.capacity() * size_of::<Rect>();
    drop(core);
    budget.release(core_bytes);

    // Merge bands that overlap by a third of the shorter one.
    bands.sort_unstable_by_key(|r| r.min.y);
    let mut kept = 0;
    for i in 0..bands.len() {
        let mut r = bands[i];
        while kept > 0 {
            let above: Rect = bands[kept - 1];
            let overlap = above.max.y.min(r.max.y) - above.min.y.max(r.min.y);
            if overlap * 3 < above.dy().min(r.dy()) {
                break;
            }
            r = union(above, r);
            kept -= 1;
        }
        bands[kept] = r;
        kept += 1;
    }
    bands.truncate(kept);

    // Dots, commas and accents join the nearest band they are within a quarter height of.
    let mut lines = Vec::new();
    budget.reserve(&mut lines, bands.len())?;
    lines.extend_from_slice(&bands);
    for r in comps.iter().filter_map(text).filter(|r| !is_core(r)) {
        // Twice the centre, to stay in integers.
        let c = r.min.y + r.max.y;
        let i = bands.partition_point(|b| b.min.y * 2 <= c);
        let near = (i.saturating_sub(2)..bands.len().min(i + 2))
            .filter(|&j| {
                let b = bands[j];
                let slack = b.dy() / 4;
                c >= 2 * (b.min.y - slack) && c <= 2 * (b.max.y + slack)
            })
            .min_by_key(|&j| (bands[j].min.y + bands[j].max.y - c).abs());
        if let Some(j) = near {
            lines[j] = union(lines[j], r);
        }
    }
    let band_bytes = bands.capacity() * size_of::<Rect>();
    drop(bands);
    budget.release(band_bytes);
    Ok(lines)
}

/// The gray crop of `line`, a box in skew-corrected rows: column `x` is read at the row plus
/// its shift, clamped to the page. The pixels stay charged to `budget`.
fn crop(
    page: &Bitmap,
    line: Rect,
    tan: f64,
    budget: &Budget,
    cancel: &AtomicBool,
) -> Result<Bitmap, Error> {
    let (w, h) = (line.dx() as usize, line.dy() as usize);
    let mut out = Bitmap::new_in(w, h, 8, budget)?;
    let xc = page.width as f64 / 2.0;
    let last = page.height as isize - 1;
    for x in 0..w {
        check_cancel(cancel)?;
        let col = line.min.x as usize + x;
        let off = shift(col as isize, tan, xc);
        for y in 0..h {
            let row = (line.min.y + y as isize + off).clamp(0, last);
            out.set(x, y, page.at(col, row as usize));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
