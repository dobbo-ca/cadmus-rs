//! perfx <eng.traineddata> <testdata> <class> <iters>: one class, one thread; prints min ms and a
//! hash of the output. Measurement only, not committed.
use cadmus::imaging::{self, Bitmap};
use cadmus::recog::Recognizer;
use cadmus::Limits;
use std::hint::black_box;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b {
        *h = (*h ^ u64::from(x)).wrapping_mul(0x100000001b3);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model, td, class, iters) = (&a[1], &a[2], a[3].as_str(), a[4].parse::<usize>().unwrap());
    let mut lim = Limits::default();
    lim.max_threads = std::env::var("T").ok().and_then(|t| t.parse().ok()).unwrap_or(1);
    let cancel = AtomicBool::new(false);
    let raw = std::fs::read(format!("{td}/golden/gray.bin")).unwrap();
    let word = |i: usize| u32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]) as usize;
    let (w, h) = (word(0), word(4));
    let g = Bitmap::from_gray8(w, h, &raw[12..12 + w * h], &lim).unwrap();
    let bin = imaging::otsu(&g, &lim, &cancel).unwrap();
    let mut hash = 0xcbf29ce484222325u64;
    let mut best = Duration::MAX;
    let mut run = |f: &mut dyn FnMut() -> u64| {
        for _ in 0..iters {
            let t = Instant::now();
            hash = black_box(f());
            best = best.min(t.elapsed());
        }
    };
    let hb = |b: &Bitmap| {
        let mut h = 0xcbf29ce484222325u64;
        fnv(&mut h, &b.pix);
        h
    };
    let lines = |set: &str| {
        let mut f: Vec<_> = std::fs::read_dir(format!("{td}/lines/{set}"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "pgm"))
            .collect();
        f.sort();
        f.iter()
            .map(|f| Bitmap::from_pgm(&std::fs::read(f).unwrap(), &lim).unwrap())
            .collect::<Vec<_>>()
    };
    match class {
        "sauvola" => run(&mut || hb(&imaging::sauvola(&g, 15, 0.34, &lim, &cancel).unwrap())),
        "forward" => {
            let r = Recognizer::new(&std::fs::read(model).unwrap(), &lim, &cancel).unwrap();
            let ls = lines("native");
            run(&mut || {
                let mut h = 0xcbf29ce484222325u64;
                for l in &ls {
                    let t = r.recognize(l, &lim, &cancel).unwrap();
                    fnv(&mut h, t.text.as_bytes());
                    fnv(&mut h, &t.confidence.to_le_bytes());
                }
                h
            });
        }
        _ => panic!("class"),
    }
    let _ = &bin;
    println!("{class}\t{:.4}\t{hash:016x}", best.as_nanos() as f64 / 1e6);
}
