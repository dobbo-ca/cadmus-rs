//! Microbenchmark of Matrix::dot_vector (measurement only, not committed): min ns per call and a
//! hash of the output bits, for the shapes of eng.traineddata's gates and softmax.
use cadmus::nn::Matrix;
use cadmus::Limits;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let lim = Limits::default();
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for (no, ni) in [(512, 608), (96, 144), (48, 64), (111, 512), (7, 33)] {
        let m = Matrix::new(no, ni, (0..no * (ni + 1)).map(|_| r()).collect(), &lim).unwrap();
        let u: Vec<f64> = (0..ni).map(|_| r()).collect();
        let mut v = vec![0.0; no];
        let reps = 2_000_000 / (no * ni) + 1;
        let mut best = f64::MAX;
        for _ in 0..300 {
            let t = Instant::now();
            for _ in 0..reps {
                m.dot_vector(black_box(&u), black_box(&mut v)).unwrap();
            }
            best = best.min(t.elapsed().as_nanos() as f64 / reps as f64);
        }
        let h = v.iter().fold(0u64, |h, x| h.rotate_left(7) ^ x.to_bits());
        println!("{no}x{ni}\t{best:.0} ns\t{:.2} MAC/ns\t{h:016x}", (no * ni) as f64 / best);
    }
}
