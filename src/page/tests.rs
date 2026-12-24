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
    find_lines(comps, tan, xc, &Budget::new(&lim()), &nc()).unwrap()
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
    comps.push(comp(0, 140, 600, 60, 3924));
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

#[test]
fn find_lines_keeps_columns_apart() {
    // Two columns of 20 rows, letters of x-height 21 and every third one an ascender, the
    // right column lower than the left.
    for off in [0, 14, 25, 29] {
        let mut comps = Vec::new();
        for row in 0..20 {
            for (x0, y0) in [(200, 200), (1254, 200 + off)] {
                for i in 0..45 {
                    let up = if i % 3 == 0 { 9 } else { 0 };
                    let y = y0 + 50 * row;
                    comps.push(solid(x0 + 20 * i, y - up, 16, 21 + up));
                }
            }
        }
        let got = lines_of(&comps, 0.0, 1275.0);
        assert_eq!(got.len(), 40, "offset {off}: {got:?}");
        assert!(
            got.iter().all(|r| r.dx() == 896 && r.dy() == 30),
            "offset {off}: {got:?}"
        );
    }
}

/// Two rows of ten letters, 20 high, at rows 100 and 150 from column 200.
fn two_rows() -> Vec<Component> {
    let mut comps = Vec::new();
    for y in [100, 150] {
        for i in 0..10 {
            comps.push(solid(200 + 20 * i, y, 15, 20));
        }
    }
    comps
}

#[test]
fn find_lines_drops_frames_and_keeps_drop_caps_apart() {
    let rows = [Rect::new(200, 100, 395, 120), Rect::new(200, 150, 395, 170)];
    // A 600x60 field box and a 600x123 table with 3 px rules, and a vertical rule.
    let mut comps = two_rows();
    comps.push(comp(0, 90, 600, 60, 3924));
    comps.push(comp(0, 95, 600, 123, 7794));
    comps.push(solid(190, 80, 3, 95));
    assert_eq!(lines_of(&comps, 0.0, 300.0), rows);
    // A drop cap beside both rows is its own line.
    let mut comps = two_rows();
    comps.push(solid(140, 100, 50, 95));
    assert_eq!(
        lines_of(&comps, 0.0, 300.0),
        [rows[0], Rect::new(140, 100, 190, 195), rows[1]]
    );
}

#[test]
fn find_lines_keeps_small_text() {
    // A title, and a line under half its height.
    let mut comps: Vec<Component> = (0..40).map(|i| solid(100 + 50 * i, 100, 40, 80)).collect();
    comps.extend((0..30).map(|i| solid(100 + 20 * i, 400, 15, 30)));
    assert_eq!(
        lines_of(&comps, 0.0, 1000.0),
        [
            Rect::new(100, 100, 2090, 180),
            Rect::new(100, 400, 695, 430)
        ]
    );
}

/// Thirty letters of body text, 22 high, at row 300 from column 200.
fn body_row() -> Vec<Component> {
    (0..30).map(|i| solid(200 + 20 * i, 300, 15, 22)).collect()
}

#[test]
fn find_lines_orders_a_row_left_to_right() {
    // A label with one descender, and its value across a wide gap.
    let mut comps: Vec<Component> = (0..10).map(|i| solid(800 + 20 * i, 100, 15, 20)).collect();
    comps.extend((0..10).map(|i| solid(200 + 20 * i, 100, 15, if i == 3 { 28 } else { 20 })));
    assert_eq!(
        lines_of(&comps, 0.0, 500.0),
        [Rect::new(200, 100, 395, 128), Rect::new(800, 100, 995, 120)]
    );
}

#[test]
fn find_lines_keeps_marks_with_headings() {
    let body = Rect::new(200, 300, 795, 322);
    // A large heading with the dot of an i and a period.
    let mut comps = body_row();
    comps.extend((0..6).map(|i| solid(200 + 80 * i, 100, 60, 107)));
    comps.push(solid(262, 100, 15, 15));
    comps.push(solid(675, 192, 15, 15));
    assert_eq!(
        lines_of(&comps, 0.0, 500.0),
        [Rect::new(200, 100, 690, 207), body]
    );
    // A lowercase heading, the dot of its i well above it.
    let mut comps = body_row();
    comps.extend((0..6).map(|i| solid(200 + 40 * i, 100, 30, 52)));
    comps.push(solid(210, 80, 10, 10));
    assert_eq!(
        lines_of(&comps, 0.0, 500.0),
        [Rect::new(200, 80, 430, 152), body]
    );
}

#[test]
fn find_lines_tells_underlines_from_frames() {
    let rows = [Rect::new(200, 100, 395, 120), Rect::new(200, 150, 395, 170)];
    // An underline joined to the descenders of its heading is kept.
    let mut comps = two_rows();
    comps.push(comp(200, 300, 720, 73, 8100));
    assert_eq!(
        lines_of(&comps, 0.0, 500.0),
        [rows[0], rows[1], Rect::new(200, 300, 920, 373)]
    );
    // A box only twice as wide as high, around both rows, is not.
    let mut comps = two_rows();
    comps.push(comp(180, 80, 240, 120, 2124));
    assert_eq!(lines_of(&comps, 0.0, 300.0), rows);
}

#[test]
fn find_lines_keeps_rows_apart_beside_larger_text() {
    let rows = [Rect::new(200, 100, 395, 120), Rect::new(200, 150, 395, 170)];
    // A drop cap three times the text height.
    let mut comps = two_rows();
    comps.push(solid(140, 100, 50, 60));
    assert_eq!(
        lines_of(&comps, 0.0, 300.0),
        [rows[0], Rect::new(140, 100, 190, 160), rows[1]]
    );
    // A drop cap beside a row with a parenthesis.
    let mut comps = two_rows();
    comps[0] = solid(200, 100, 15, 39);
    comps.push(solid(140, 100, 50, 80));
    assert_eq!(
        lines_of(&comps, 0.0, 300.0),
        [
            Rect::new(200, 100, 395, 139),
            Rect::new(140, 100, 190, 180),
            rows[1]
        ]
    );
    // A heading left of a gutter, two rows of body text right of it.
    let mut comps: Vec<Component> = (0..4).map(|i| solid(810 + 50 * i, 100, 40, 54)).collect();
    for y in [90, 140] {
        comps.extend((0..10).map(|i| solid(1075 + 20 * i, y, 15, 30)));
    }
    assert_eq!(
        lines_of(&comps, 0.0, 700.0),
        [
            Rect::new(1075, 90, 1270, 120),
            Rect::new(810, 100, 1000, 154),
            Rect::new(1075, 140, 1270, 170),
        ]
    );
}

#[test]
fn find_lines_joins_a_row_cut_at_dashes() {
    let word = |x0: isize| (0..5).map(move |i| solid(x0 + 20 * i, 100, 15, 22));
    let mut comps: Vec<Component> = word(200).chain(word(384)).collect();
    comps.extend([solid(320, 109, 14, 3), solid(345, 109, 14, 3)]);
    assert_eq!(
        lines_of(&comps, 0.0, 300.0),
        [Rect::new(200, 100, 479, 122)]
    );
}

#[test]
fn find_lines_honours_cancel() {
    let budget = Budget::new(&lim());
    let got = find_lines(&two_rows(), 0.0, 300.0, &budget, &AtomicBool::new(true));
    assert_eq!(got, Err(Error::Cancelled));
}

#[test]
fn baselines_carry_the_skew() {
    let tan = 2f64.to_radians().tan();
    let mut comps = Vec::new();
    for row in [100, 200, 300] {
        for x in (0..980).step_by(40) {
            comps.push(solid(x, row + shift(x + 10, tan, 500.0), 20, 20));
        }
    }
    // A scanner border is too big to count.
    comps.push(solid(0, 0, 1000, 400));
    let budget = Budget::new(&lim());
    let base = baselines(&comps, 1000, 400, &budget, &nc()).unwrap();
    let got = skew_angle(&base, &lim(), &nc()).unwrap().to_degrees();
    assert!((got - 2.0).abs() <= 0.2, "{got}");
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
            // The centre, not the edges: the crop has a margin, and the skew is not exactly 0.
            let y = (w.bounds.min.y + w.bounds.max.y) / 2;
            let inside = w.bounds.min.x >= b.min.x - 4
                && w.bounds.max.x <= b.max.x + 4
                && (b.min.y..=b.max.y).contains(&y);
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
        let got = read(&r, pix);
        let mean = mean_cer(&got, &corpus);
        eprintln!("{name} page: mean CER {mean:.4}");
        assert!(mean <= 0.03, "{name}: mean CER = {mean:.4}");
        // Boxes are in the page's own pixels, so on the sheared page they follow the shear.
        let tan = if name == "framed" { 0.0 } else { tan };
        for (line, b) in got.iter().zip(&boxes) {
            for w in &line.words {
                let mid = (w.bounds.min.x + w.bounds.max.x) / 2;
                let off = shift(mid, tan, W as f64 / 2.0);
                let y = (w.bounds.min.y + w.bounds.max.y) / 2 - off;
                assert!(y >= b.min.y && y <= b.max.y, "{name}: {w:?} is off {b:?}");
            }
        }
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
    // A line too wide once scaled is left out; it does not fail the page.
    let narrow = Limits {
        max_width: 1000,
        ..lim()
    };
    let long = page(1000, 100, &|i| {
        let (x, y) = (i % 1000, i / 1000);
        if (40..50).contains(&y) && x % 30 < 20 {
            0
        } else {
            255
        }
    });
    assert_eq!(r.recognize_page(&long, &narrow, &nc()), Ok(Vec::new()));
    // So is one that only the scaler's rounding takes over: 973x35 scales to 1001 wide.
    let just_over = page(1000, 100, &|i| {
        let (x, y) = (i % 1000, i / 1000);
        if (40..67).contains(&y) && (10..975).contains(&x) && (x - 10) % 30 < 20 {
            0
        } else {
            255
        }
    });
    assert_eq!(r.recognize_page(&just_over, &narrow, &nc()), Ok(Vec::new()));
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
