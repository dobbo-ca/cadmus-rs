//! Page-level OCR: find the text lines of a page, crop each one and recognize it.
//!
//! Lines are clusters of the connected components of the Otsu binarization, so the rules of a
//! form do not join them as they would in a projection profile, and are cut at wide gaps, so that
//! columns stay apart. Skew is taken out by shearing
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
    /// corrected. Text side by side with a gap wider than about twice its height (columns, a form's
    /// label and value) gives separate lines, ordered by row. A line too wide for `limits` once
    /// scaled to the network's height is left out.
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
        // One pool for every stage and line: the calls below each make their own ledger.
        let limits = &Limits {
            pool: Budget::new(limits).pool().cloned(),
            ..limits.clone()
        };
        let budget = Budget::new(limits);
        let bin = otsu(page, limits, cancel)?;
        budget.charge(bin.pix.len())?;
        let comps = conn_comp(&bin, 8, &left(&budget), cancel)?;
        let comps_bytes = comps.capacity() * size_of::<Component>();
        budget.charge(comps_bytes)?;
        // The skew search holds 8 bytes per ink pixel, so a mostly dark page (a scanner border,
        // a photo) is measured on the bottom edges of its components instead.
        let ink: usize = comps.iter().map(|c| c.pixels).sum();
        let tan = if ink <= page.width * page.height / 4 {
            skew_angle(&bin, &left(&budget), cancel)?.tan()
        } else {
            let base = baselines(&comps, page.width, page.height, &budget, cancel)?;
            let angle = skew_angle(&base, &left(&budget), cancel)?;
            base.free_in(&budget);
            angle.tan()
        };
        bin.free_in(&budget);

        let xc = page.width as f64 / 2.0;
        let bands = find_lines(&comps, tan, xc, &budget, cancel)?;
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
            let narrowest = self.net.x_scale.saturating_add(1);
            if scaled < narrowest.saturating_mul(rect.dy() as usize) {
                continue;
            }
            // Too wide for the limits once scaled: one such line must not cost the others.
            // Rounded up, as the scaler rounds to nearest.
            let scaled_width = scaled.div_ceil(rect.dy() as usize);
            if limits
                .check_plane(scaled_width, self.net.input_height)
                .is_err()
            {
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

/// Components looked back over, or around, for the segment another belongs to.
// ponytail: a fixed window keeps a page of specks linear; index by row if pages with dozens of
// columns show split lines.
const WINDOW: usize = 64;

/// A piece of a line: its box, its tallest component and the widest gap it reaches across.
#[derive(Clone, Copy)]
struct Seg {
    r: Rect,
    tallest: isize,
    reach: isize,
}

/// The space between two boxes side by side; negative if they share columns.
fn gap(a: Rect, b: Rect) -> isize {
    (b.min.x - a.max.x).max(a.min.x - b.max.x)
}

/// Heights too different for one line, as a drop cap and the text beside it: the taller is over
/// twice the text height and over twice the other.
fn apart(a: isize, b: isize, median: isize) -> bool {
    a.max(b) > 2 * median && a.max(b) > 2 * a.min(b)
}

/// A dot, comma or hyphen of text `tallest` high: small both ways, so never a line of its own.
fn is_mark(r: Rect, tallest: isize) -> bool {
    3 * r.dx().max(r.dy()) <= tallest
}

/// The median height of the boxes that are not dots or noise.
fn median_height(boxes: impl Iterator<Item = Rect>) -> Option<isize> {
    let mut heights = [0usize; MAX_HEIGHT + 1];
    for r in boxes {
        if r.dy() as usize >= MIN_HEIGHT {
            heights[r.dy() as usize] += 1;
        }
    }
    let total: usize = heights.iter().sum();
    let mut seen = 0;
    let median = heights.iter().position(|&n| {
        seen += n;
        total > 0 && seen * 2 >= total
    });
    median.map(|m| m as isize)
}

/// Line boxes (ink, not padded) in skew-corrected rows, top to bottom. The boxes stay charged
/// to `budget`.
fn find_lines(
    comps: &[Component],
    tan: f64,
    xc: f64,
    budget: &Budget,
    cancel: &AtomicBool,
) -> Result<Vec<Rect>, Error> {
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
    let Some(page_median) = median_height(comps.iter().filter_map(text)) else {
        return Ok(Vec::new());
    };

    let mut rest = Vec::new();
    for c in comps {
        check_cancel(cancel)?;
        // Against the text height: a vertical rule, or the sparse frame of a box or a table.
        let (w, h) = (c.bounds.dx(), c.bounds.dy());
        let big = h > 2 * page_median;
        let rule = big && w * 12 < h;
        // Under an eighth ink: an underlined word is denser.
        let frame = big && c.pixels.saturating_mul(8) < w.saturating_mul(h) as usize;
        if rule || frame {
            continue;
        }
        if let Some(r) = text(c) {
            budget.push(&mut rest, r)?;
        }
    }

    // Each pass takes the text of one size; what is much smaller and not part of it is left for
    // the next. The median at least halves each time, so there are only a few passes.
    let mut lines: Vec<Rect> = Vec::new();
    while let Some(median) = median_height(rest.iter().copied()) {
        let is_core = |r: &Rect| r.dy() * 2 >= median;
        let mut core = Vec::new();
        for &r in rest.iter().filter(|r| is_core(r)) {
            budget.push(&mut core, r)?;
        }
        rest.retain(|r| !is_core(r));
        core.sort_unstable_by_key(|r: &Rect| (r.min.y + r.max.y, r.min.x));

        // Cluster by centre, then cut each cluster at wide gaps, so that columns stay apart.
        // The thresholds follow the height, so headings work.
        let mut segs: Vec<Seg> = Vec::new();
        let mut start = 0;
        while start < core.len() {
            check_cancel(cancel)?;
            let (mut centres, mut tall, mut n, mut tallest) = (0f64, 0f64, 0f64, 0);
            let mut end = start;
            while let Some(&r) = core.get(end) {
                let (c, h) = ((r.min.y + r.max.y) as f64 / 2.0, r.dy() as f64);
                if end > start
                    && ((c - centres / n).abs() > 0.4 * h.max(tall / n)
                        || apart(r.dy(), tallest, median))
                {
                    break;
                }
                (centres, tall, n) = (centres + c, tall + h, n + 1.0);
                tallest = tallest.max(r.dy());
                end += 1;
            }
            let reach = (2.0 * tall / n) as isize;
            let row = &mut core[start..end];
            row.sort_unstable_by_key(|r| r.min.x);
            let seg = |r: Rect| Seg {
                r,
                tallest: r.dy(),
                reach,
            };
            let mut cur = seg(row[0]);
            for &r in &row[1..] {
                if r.min.x - cur.r.max.x > reach {
                    budget.push(&mut segs, cur)?;
                    cur = seg(r);
                } else {
                    cur.r = union(cur.r, r);
                    cur.tallest = cur.tallest.max(r.dy());
                }
            }
            budget.push(&mut segs, cur)?;
            start = end;
        }
        let core_bytes = core.capacity() * size_of::<Rect>();
        drop(core);
        budget.release(core_bytes);

        // Merge segments side by side that overlap by a third of the shorter one.
        segs.sort_unstable_by_key(|s| s.r.min.y);
        let mut kept = 0usize;
        for i in 0..segs.len() {
            check_cancel(cancel)?;
            let mut s = segs[i];
            while let Some(j) = (kept.saturating_sub(WINDOW)..kept).rev().find(|&j| {
                let a = segs[j];
                let overlap = a.r.max.y.min(s.r.max.y) - a.r.min.y.max(s.r.min.y);
                // A mark reaches as far as the text it belongs to; two pieces of text only as
                // far as both do, so a heading does not reach across a gutter of body text.
                let mark = is_mark(a.r, s.tallest) || is_mark(s.r, a.tallest);
                let reach = if mark {
                    a.reach.max(s.reach)
                } else {
                    a.reach.min(s.reach)
                };
                overlap * 3 >= a.r.dy().min(s.r.dy())
                    && gap(a.r, s.r) <= reach
                    && (mark || !apart(a.tallest, s.tallest, median))
            }) {
                let a = segs[j];
                s = Seg {
                    r: union(a.r, s.r),
                    tallest: a.tallest.max(s.tallest),
                    reach: a.reach.max(s.reach),
                };
                segs.copy_within(j + 1..kept, j);
                kept -= 1;
            }
            segs[kept] = s;
            kept += 1;
        }
        segs.truncate(kept);
        segs.sort_unstable_by_key(|s| s.r.min.y);

        // Dots, commas and accents join the nearest segment within a third of its height.
        let base = lines.len();
        budget.reserve(&mut lines, segs.len())?;
        lines.extend(segs.iter().map(|s| s.r));
        rest.retain(|&r| {
            // Twice the centre, to stay in integers.
            let c = r.min.y + r.max.y;
            let i = segs.partition_point(|s| s.r.min.y * 2 <= c);
            let near = (i.saturating_sub(WINDOW / 2)..segs.len().min(i + WINDOW / 2))
                .filter(|&j| {
                    let s = segs[j];
                    let slack = s.r.dy() / 3;
                    c >= 2 * (s.r.min.y - slack)
                        && c <= 2 * (s.r.max.y + slack)
                        && gap(s.r, r) <= s.reach
                })
                .min_by_key(|&j| (segs[j].r.min.y + segs[j].r.max.y - c).abs());
            if let Some(j) = near {
                lines[base + j] = union(lines[base + j], r);
            }
            near.is_none()
        });
        check_cancel(cancel)?;
        let seg_bytes = segs.capacity() * size_of::<Seg>();
        drop(segs);
        budget.release(seg_bytes);
    }
    let rest_bytes = rest.capacity() * size_of::<Rect>();
    drop(rest);
    budget.release(rest_bytes);
    // By row, then left to right: boxes are of one row if each holds the other's centre.
    lines.sort_unstable_by_key(|r| (r.min.y + r.max.y, r.min.x));
    for row in lines
        .chunk_by_mut(|a, b| b.min.y + b.max.y < 2 * a.max.y && a.min.y + a.max.y > 2 * b.min.y)
    {
        row.sort_unstable_by_key(|r| r.min.x);
    }
    // A dash is too small to count when a row is cut, and can close the gap once it has joined.
    lines.dedup_by(|next, kept| {
        let row = next.min.y + next.max.y < 2 * kept.max.y
            && kept.min.y + kept.max.y > 2 * next.min.y;
        let join = row && gap(*kept, *next) <= kept.dy().min(next.dy());
        if join {
            *kept = union(*kept, *next);
        }
        join
    });
    Ok(lines)
}

/// The bottom edge of every component of text size, as a 1bpp page: what the skew is measured
/// on when the page itself is mostly dark. The pixels stay charged to `budget`.
fn baselines(
    comps: &[Component],
    width: usize,
    height: usize,
    budget: &Budget,
    cancel: &AtomicBool,
) -> Result<Bitmap, Error> {
    let mut out = Bitmap::new_in(width, height, 1, budget)?;
    for c in comps {
        check_cancel(cancel)?;
        let b = c.bounds;
        let (w, h) = (b.dx() as usize, b.dy() as usize);
        if (MIN_HEIGHT..=MAX_HEIGHT).contains(&h) && w <= h * 20 {
            for x in b.min.x..b.max.x {
                out.set(x as usize, b.max.y as usize - 1, 1);
            }
        }
    }
    Ok(out)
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
