use super::*;
use crate::recog::tests::{CorpusLine, cer, load_corpus, real_recognizer};

fn lim() -> Limits {
    Limits::default()
}

fn nc() -> AtomicBool {
    AtomicBool::new(false)
}

/// A solid component, or a hollow one with `pixels` of ink.
fn comp(x: isize, y: isize, w: isize, h: isize, pixels: usize) -> Component {
    Component {
        bounds: Rect::new(x, y, x + w, y + h),
        pixels,
    }
}

fn solid(x: isize, y: isize, w: isize, h: isize) -> Component {
    comp(x, y, w, h, (w * h) as usize)
}

fn lines_of(comps: &[Component], tan: f64, xc: f64) -> Vec<Rect> {
    find_lines(comps, tan, xc, &Budget::new(&lim())).unwrap()
}

#[test]
fn find_lines_orders_joins_and_drops() {
    let mut comps = Vec::new();
    // The lower line first: the order is by row, not by input.
    for x in [10, 30, 50] {
        comps.push(solid(x, 200, 15, 20));
    }
    for x in [10, 30, 50] {
        comps.push(solid(x, 100, 15, 20));
    }
    // A comma and the dot of an i on the upper line.
    comps.push(solid(70, 117, 4, 7));
    comps.push(solid(33, 95, 4, 4));
    // A field box and a rule between the lines.
    comps.push(comp(0, 140, 200, 40, 500));
    comps.push(solid(0, 160, 500, 3));
    // A heading three times the body size.
    for x in [10, 60] {
        comps.push(solid(x, 300, 40, 60));
    }
    assert_eq!(
        lines_of(&comps, 0.0, 250.0),
        [
            Rect::new(10, 95, 74, 124),
            Rect::new(10, 200, 65, 220),
            Rect::new(10, 300, 100, 360),
        ]
    );
    assert!(lines_of(&[], 0.0, 250.0).is_empty());
    assert!(lines_of(&[solid(0, 0, 3, 3)], 0.0, 250.0).is_empty());
}

#[test]
fn find_lines_takes_out_skew() {
    let (tan, xc) = (0.05, 500.0);
    let mut comps = Vec::new();
    for row in [100, 140] {
        for x in (0..980).step_by(40) {
            comps.push(solid(x, row + shift(x + 10, tan, xc), 20, 20));
        }
    }
    assert_eq!(
        lines_of(&comps, tan, xc),
        [Rect::new(0, 100, 980, 120), Rect::new(0, 140, 980, 160)]
    );
}

const W: usize = 2550;
const H: usize = 3300;

/// The corpus lines pasted down a white Letter page, and the box of each.
fn corpus_page(lines: &[CorpusLine]) -> (Vec<u8>, Vec<Rect>) {
    let mut pix = vec![255u8; W * H];
    let mut boxes = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let (x0, y0) = (200, 200 + 200 * i);
        for y in 0..l.image.height {
            for x in 0..l.image.width {
                pix[(y0 + y) * W + x0 + x] = l.image.at(x, y);
            }
        }
        let (x0, y0) = (x0 as isize, y0 as isize);
        boxes.push(Rect::new(
            x0,
            y0,
            x0 + l.image.width as isize,
            y0 + l.image.height as isize,
        ));
    }
    (pix, boxes)
}

fn read(r: &Recognizer, pix: &[u8]) -> Vec<Line> {
    let page = Bitmap::from_gray8(W, H, pix, &lim()).unwrap();
    r.recognize_page(&page, &lim(), &nc()).unwrap()
}

fn mean_cer(got: &[Line], want: &[CorpusLine]) -> f64 {
    assert_eq!(got.len(), want.len(), "{got:#?}");
    let total: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| cer(&g.text, &w.oracle))
        .sum();
    total / want.len() as f64
}

#[test]
fn real_model_reads_a_page() {
    let Some(r) = real_recognizer() else {
        eprintln!("eng.traineddata not present; skipping");
        return;
    };
    let corpus = load_corpus("native");
    let (mut pix, boxes) = corpus_page(&corpus);

    let got = read(&r, &pix);
    let mean = mean_cer(&got, &corpus);
    eprintln!("clean page: mean CER {mean:.4}");
    assert!(mean <= 0.01, "mean CER = {mean:.4}");
    for (line, b) in got.iter().zip(&boxes) {
        for w in &line.words {
            // Two pixels of play for a skew estimate that is not exactly zero.
            let inside = w.bounds.min.x >= b.min.x - 2
                && w.bounds.min.y >= b.min.y - 2
                && w.bounds.max.x <= b.max.x + 2
                && w.bounds.max.y <= b.max.y + 2;
            assert!(inside, "{w:?} is outside {b:?}");
        }
    }
    assert_eq!(read(&r, &pix), got, "a page reads the same twice");

    // A ruled frame around the text, then the whole page sheared by 2 degrees.
    for i in 0..3 {
        for x in 100..2450 {
            pix[(100 + i) * W + x] = 0;
            pix[(3000 + i) * W + x] = 0;
        }
        for y in 100..3003 {
            pix[y * W + 100 + i] = 0;
            pix[y * W + 2450 + i] = 0;
        }
    }
    let tan = 2f64.to_radians().tan();
    let mut sheared = vec![255u8; W * H];
    for x in 0..W {
        let off = shift(x as isize, tan, W as f64 / 2.0);
        for y in 0..H {
            let from = y as isize - off;
            if (0..H as isize).contains(&from) {
                sheared[y * W + x] = pix[from as usize * W + x];
            }
        }
    }
    for (name, pix) in [("framed", &pix), ("framed and sheared", &sheared)] {
        let mean = mean_cer(&read(&r, pix), &corpus);
        eprintln!("{name} page: mean CER {mean:.4}");
        assert!(mean <= 0.03, "{name}: mean CER = {mean:.4}");
    }
}

#[test]
fn real_model_survives_pages_without_text() {
    let Some(r) = real_recognizer() else {
        eprintln!("eng.traineddata not present; skipping");
        return;
    };
    let page = |w: usize, h: usize, f: &dyn Fn(usize) -> u8| {
        let pix: Vec<u8> = (0..w * h).map(f).collect();
        Bitmap::from_gray8(w, h, &pix, &lim()).unwrap()
    };
    let blank = page(600, 400, &|_| 255);
    assert_eq!(r.recognize_page(&blank, &lim(), &nc()), Ok(Vec::new()));
    assert_eq!(
        r.recognize_page(&blank, &lim(), &AtomicBool::new(true)),
        Err(Error::Cancelled)
    );
    let noise = |i: usize| ((i as u32).wrapping_mul(2_654_435_761) >> 24) as u8;
    for p in [
        page(0, 0, &|_| 0),
        page(1, 1, &|_| 0),
        page(1, 400, &|_| 0),
        page(40, 40, &|_| 0),
        page(600, 400, &|_| 0),
        page(200, 100, &noise),
        page(600, 400, &noise),
    ] {
        r.recognize_page(&p, &lim(), &nc()).unwrap();
    }
}
