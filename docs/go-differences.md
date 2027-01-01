# Differences from the Go library

- No PNG: `cadmusdump -activations` and the line corpus read binary PGM. The corpus
  (`tests/data/lines`) is the Go repo's PNGs converted with Go's `color.GrayModel`. Ids 0004
  and 0008 are not used.
- Go panics on bad arguments (wrong depth, empty bitmap, bad connectivity) become `Error`s.
- `tessdata`: a unicharset must be UTF-8; layer nesting is capped at 64; strings read from the
  model (layer names, the spec and the version string) are lossily decoded.
  `imaging::scale_gray` rejects an empty source.
- `imaging::sauvola` sums a window of 4105 pixels or more (a sum of up to 2^32 and over) in 64 bits;
  Go and Leptonica let the 32-bit sum wrap, which loses the ink on a light page.
- `imaging::scale_gray` places the pixels of an image more than 2^20 pixels wide or high, before or
  after the scaling (over the default `max_width` and `max_height`), in f64. Go and Leptonica use
  f32, which misplaces them; the area map then weighs them wrongly and Go can panic.
- `nn::tanh` and `nn::logistic` return NaN for a NaN input, where Go's table lookup panics (a
  forward pass that reaches one fails with `Error::Network`).
- `Recognizer` owns the dawgs and builds a `dict::Dict` view on demand (`Go: r.Dict`, now
  `set_lexicon(bool)`).
- The tap that `recog.BuildWithTap` wraps around every layer is `nn::Ctx::tap`
  (`Recognizer::forward_tap`).
- `Recognizer::recognize_into` and `recog::Workspace` have no Go counterpart: Go has no API that
  reuses buffers between calls ([performance.md](performance.md)). The output is the same.
- The int8 models of tessdata_fast load and run; Go refuses them. The integer arithmetic is
  Tesseract's; the floating point around it (gates, state, scales) is f64, where a stock Tesseract 5
  uses f32. `cadmusdump -activations` prints the integers (-127 to 127) an int8 network holds,
  except for a softmax.

Not ported: `internal/nn/gen` (the tables generator, `//go:build ignore`; the tables are carried
over as `src/nn/tables.rs`), `internal/nofma_test.go` (it checks Go's arm64 output for fused
multiply-adds; Rust never fuses, and `matrix_dot_vector_does_not_fuse_multiply_add` checks the
dot product), `tests/data/fetch.sh` (the CI image fetches the model instead, see [testing.md](testing.md)),
`tests/data/lines/gen.sh`, the C golden generators (kept under `tests/data/golden/gen` for
provenance); `BenchmarkRecognizeLine` is `examples/bench.rs` (see [benchmarks.md](benchmarks.md)).

## Errors

Errors: Go's errors are all `fmt.Errorf` strings per package, so `Error` has one variant per Go
package (`Tessdata`, `Network`, `Imaging`, `Recog`) plus the limit variants (`ModelLimit`,
`PixelLimit`, `AllocLimit`, `OutOfMemory`, `Cancelled`).
