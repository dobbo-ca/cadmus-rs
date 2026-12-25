# CI image: every check runs in a BuildKit build of this file, so CI and a local `docker buildx build` use the same toolchain.
# The one dependency (rayon) is fetched in the `deps` stage, before the source is copied, into the
# registry cache mount that the stages that build use (an id of its own, like the target mounts), so a
# commit that does not touch a manifest or a lockfile does not fetch again. The fuzz crate
# (libfuzzer-sys, and rayon through the library) has its own `cargo fetch` layer in `fuzz-tools`.
# Every tool is installed in a stage before `COPY . .`, so a new commit does not install it again.
FROM rust:1.99.1-bookworm AS toolchain
RUN rustup component add rustfmt clippy && rustup target add aarch64-unknown-linux-gnu
WORKDIR /src

# The manifest and lockfile of the crate, with a stub target, so the fetch only runs again when
# they change. The fuzz and tool stages do not build on it.
FROM toolchain AS deps
COPY Cargo.toml Cargo.lock ./
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry \
    mkdir -p src && touch src/lib.rs && cargo fetch --locked

FROM deps AS src
COPY . .

# The models, for the stages that must not skip without them: a failed fetch or a wrong hash fails
# the build. /eng.traineddata is the tessdata_best eng model; /fast holds the tessdata_fast (int8)
# models of eng and fra and, as *_best, the tessdata_best ones they are compared with.
FROM rust:1.99.1-bookworm AS model
RUN curl -fsSL --retry 3 -o /eng.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/4.1.0/eng.traineddata \
    && echo "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba  /eng.traineddata" | sha256sum -c -
RUN mkdir /fast && cp /eng.traineddata /fast/eng_best.traineddata \
    && for e in \
         "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2 tessdata_fast eng eng" \
         "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca tessdata_fast fra fra" \
         "907743d98915c91a3906dfbf6e48b97598346698fe53aaa797e1a064ffcac913 tessdata_best fra fra_best"; do \
         set -- $e \
         && curl -fsSL --retry 3 -o "/fast/$4.traineddata" "https://github.com/tesseract-ocr/$2/raw/4.1.0/$3.traineddata" \
         && echo "$1  /fast/$4.traineddata" | sha256sum -c - || exit 1; \
       done

# Stock Tesseract, the reference for the int8 models: a program of the CI image only, nothing links
# it. It must be 5.5.1 or later (or 4.1): 5.0 to 5.5.0 draw the taps outside the image from another
# generator. ImageMagick renders the French lines. /out has the line images and their texts.
FROM debian:forky-20261218-slim@sha256:bb5ddb306e3f22778718ecf5a431d5238d01301ff307429a3f0ca9f3fbd0015c AS tesseract
RUN rm -f /etc/apt/sources.list.d/* \
    && echo 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261218T000000Z forky main' > /etc/apt/sources.list \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends tesseract-ocr imagemagick fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* && tesseract --version
COPY --from=model /fast /fast
COPY tests/data/lines /lines
COPY tests/fast /tests-fast
RUN sh /tests-fast/tesseract.sh /fast /lines /tests-fast/fra.txt /out

# The checks run in the build, so a red check fails the build; a rerun of the same source is a
# BuildKit cache hit. The registry and target dirs are cache mounts, so they persist across builds.
# Every target mount has an id of its own (repo and stage): BuildKit keys a mount without an id by
# its path, so every build on a shared BuildKit daemon would share /src/target.
FROM src AS ci
# The aarch64 release build is of the library only: linking cadmusdump would need the cross linker.
# The arm64 stage runs on a native arm64 runner and builds everything for its own architecture.
# The tessdata_best eng model (15 MB, not in the repository). The tests that need it skip without
# it, so a failed fetch only loses them; with it they check the loader, the network and both
# decoders on the real model and the line corpus.
RUN curl -fsSL --retry 3 -o tests/data/eng.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/4.1.0/eng.traineddata \
    && echo "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba  tests/data/eng.traineddata" | sha256sum -c - \
    || { echo "model fixture not fetched: the model tests will skip"; rm -f tests/data/eng.traineddata; }
# The int8 models and what stock Tesseract reads with them: these tests must not skip, so a failed
# fetch fails the build.
COPY --from=model /fast tests/data/fast
COPY --from=tesseract /out tests/data/fast
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-ci,target=/src/target \
    cargo fmt --check
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-ci,target=/src/target \
    cargo clippy --locked --all-targets -- -D warnings
# Without the `rayon` feature: everything compiles, and the serial path passes its test.
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-ci,target=/src/target \
    cargo clippy --locked --all-targets --no-default-features -- -D warnings \
    && cargo test --locked --no-default-features --lib -- par::
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-ci,target=/src/target \
    cargo test --locked -- --nocapture
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-ci,target=/src/target \
    cargo build --locked --release --target aarch64-unknown-linux-gnu --lib

# aarch64 tests, built and run natively (the arm64 job runs on an arm64 runner). The model is not
# fetched, so the tests that need it skip; the arithmetic they pin is compared with Go by the
# parity job. There is no SIMD tier, so there is one run, of only the tests that
# the target changes: the float code, where aarch64 fuses multiply-adds and rounds differently
# (nn:: holds the activation functions and the matrix kernels, imaging:: the scaling and
# thresholding, recog:: the normalization, beam search and the forward pass on a synthetic network).
# The rest (the container parser, the dictionaries) is plain integer and logic code that the full
# suite runs natively in `ci`; Go parity on the whole is the parity stage.
FROM src AS arm64
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-arm64,target=/src/target \
    cargo test --locked --lib -- nn:: imaging:: recog:: tessdata::network

# Go parity: the Go oracle writes the inputs and runs them; the Rust example runs the same inputs;
# the two output trees must be equal.
FROM golang:1.27-bookworm AS go-oracle
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src
COPY tests/parity/go tests/parity/go
# oracle-v4: the same oracle built with GOAMD64=v4, for the v4 column of the bench (docs/performance.md).
RUN --mount=type=cache,id=cadmus-rs-go-build,target=/root/.cache/go-build cd tests/parity/go/oracle && go build -o /out/oracle . \
    && GOAMD64=v4 go build -o /out/oracle-v4 . \
    && cd ../upstream && go build -o /out/cadmusdump ./cmd/cadmusdump

# The inputs are a stage of their own: go-run-arm64 takes them without the run of the whole corpus.
FROM go-oracle AS go-inputs
COPY tests/data tests/data
COPY --from=model /eng.traineddata /model/eng.traineddata
RUN /out/oracle -model /model/eng.traineddata -gen tests/data /inputs \
    && ls /inputs | wc -l && du -sh /inputs

FROM go-inputs AS go-run
RUN /out/oracle -model /model/eng.traineddata /inputs /go-out && ls /go-out | wc -l && du -sh /go-out
# cadmusdump with each flag (and with all three), and its activation dump of one line image (the Go
# tool reads a PNG, the Rust one a PGM: the oracle writes the PNG from the PGM).
RUN mkdir /go-dump && cd /go-dump \
    && /out/cadmusdump /model/eng.traineddata > default.txt \
    && /out/cadmusdump -unicharset /model/eng.traineddata > unicharset.txt \
    && /out/cadmusdump -recoder /model/eng.traineddata > recoder.txt \
    && /out/cadmusdump -dawgs /model/eng.traineddata > dawgs.txt \
    && /out/cadmusdump -unicharset -recoder -dawgs /model/eng.traineddata > all.txt \
    && /out/oracle -topng /src/tests/data/lines/h36/0001.pgm /tmp/line.png \
    && /out/cadmusdump -activations /model/eng.traineddata /tmp/line.png > activations.txt \
    && wc -c *.txt

# The Go trees are bind mounts from go-run, not COPY: a COPY of the output tree after `COPY . .`
# would run again on every commit. The mounts are `rw` (the writes are thrown away after the RUN):
# BuildKit keys a read-only mount by a hash of its content, a rw mount by go-run's own cache key.
# The Rust output is deleted in the same RUN, so the layer (and the cache export) stays empty.
FROM src AS parity
COPY --from=go-oracle /out/oracle /usr/local/bin/oracle
COPY --from=model /eng.traineddata /model/eng.traineddata
# The Rust oracle runs four times on the same inputs: with one thread (`-threads 1`, no pool, nothing
# spawned), with the default `max_threads` (every CPU) on the crate's shared pool (the default `-pool
# shared`: no caller pool), on a caller's pool (`-pool caller`) and on workers the call builds for
# itself (`-pool percall`), and every output must equal the Go output. The four runs are separate
# processes started together, each with its own output tree; the trees are compared one after the
# other (explain.sh uses fixed paths).
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-parity,target=/src/target \
    --mount=type=bind,from=go-run,source=/inputs,target=/inputs,rw \
    --mount=type=bind,from=go-run,source=/go-out,target=/go-out,rw \
    cargo build --locked --release --example oracle \
    && echo "$(ls /inputs | wc -l) inputs, $(ls /go-out | wc -l) outputs" \
    && [ "$(ls /go-out | wc -l)" -ge 1000 ] \
    && set -- "-threads 1" "-threads 0" "-threads 0 -pool caller" "-threads 0 -pool percall" \
    && { n=0; pids=; rc=0; \
        for t in "$@"; do \
            n=$((n+1)); echo "oracle $n: $t"; \
            { target/release/examples/oracle $t -model /model/eng.traineddata /inputs /rust-out-$n || { echo "oracle $t failed"; exit 1; }; } & \
            pids="$pids $!"; \
        done; \
        for p in $pids; do wait $p || rc=1; done; \
        [ $rc -eq 0 ]; } \
    && n=0 && for t in "$@"; do \
        n=$((n+1)); echo "compare: oracle $t" \
        && [ "$(ls /go-out | wc -l)" -eq "$(ls /rust-out-$n | wc -l)" ] \
        && { diff -rq /go-out /rust-out-$n >/tmp/diff.txt || { echo "oracle $t differs"; head -60 /tmp/diff.txt; wc -l /tmp/diff.txt; diff -r /go-out /rust-out-$n | head -120; sh tests/parity/explain.sh; exit 1; }; } \
        && rm -rf /rust-out-$n || exit 1; \
    done
# cadmusdump: the same flags on the same model path, byte for byte.
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-parity,target=/src/target \
    --mount=type=bind,from=go-run,source=/go-dump,target=/go-dump,rw \
    cargo build --locked --release --bin cadmusdump \
    && D=/src/target/release/cadmusdump && M=/model/eng.traineddata && mkdir /rust-dump \
    && $D $M > /rust-dump/default.txt \
    && $D -unicharset $M > /rust-dump/unicharset.txt \
    && $D -recoder $M > /rust-dump/recoder.txt \
    && $D -dawgs $M > /rust-dump/dawgs.txt \
    && $D -unicharset -recoder -dawgs $M > /rust-dump/all.txt \
    && $D -activations $M tests/data/lines/h36/0001.pgm > /rust-dump/activations.txt \
    && { diff -r /go-dump /rust-dump | head -60 | cut -c1-200; diff -rq /go-dump /rust-dump; } \
    && rm -rf /rust-dump
# The int8 models: Go refuses them, so the Rust outputs are compared with each other, with one
# thread, the default threads and, on a CPU with AVX-512, the x86-64-v4 build.
COPY --from=model /fast /fast
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-parity,target=/src/target \
    --mount=type=bind,from=go-run,source=/inputs,target=/inputs,rw \
    cargo build --locked --release --example oracle \
    && RUSTFLAGS="-C target-cpu=x86-64-v4 -C target-feature=+false-deps-tzcnt,+false-deps-bls" CARGO_TARGET_DIR=target/v4 \
       cargo build --locked --release --example oracle \
    && mkdir /fast-in && cp /inputs/line-*.pgm /fast-in/ && n=$(ls /fast-in | wc -l) && [ "$n" -ge 30 ] \
    && for l in eng fra; do \
        O=target/release/examples/oracle M=/fast/$l.traineddata \
        && $O -threads 1 -model $M /fast-in /fast-1 && $O -threads 0 -model $M /fast-in /fast-0 \
        && [ "$(grep -l '^forward: [0-9]' /fast-1/*.out | wc -l)" -eq "$n" ] && diff -r /fast-1 /fast-0 \
        && if grep -qw avx512bw /proc/cpuinfo; then \
             target/v4/release/examples/oracle -threads 0 -model $M /fast-in /fast-v4 && diff -r /fast-1 /fast-v4 && echo "int8 $l: v4 equal"; \
           else echo "int8 $l: no AVX-512, v4 not run"; fi \
        && echo "int8 $l: $n lines equal with 1 thread and the default threads" \
        && rm -rf /fast-1 /fast-0 /fast-v4 || exit 1; \
    done

# The int8 models on x86_64, for parity-arm64 to compare with.
FROM src AS fast-x86-64
COPY --from=model /fast /fast
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-fast,target=/src/target \
    cargo build --locked --release --example oracle && sh tests/fast/run.sh /fast-x86-64

# Go parity on aarch64: the Go oracle runs a subset of the inputs (the `.nn` vectors, the gray-scan,
# ten random bitmaps and two lines with the recognizer, and the `mut-float-*` recipes, which build
# the network and run a forward pass), and the oracle example built natively for aarch64 runs the
# same subset, with one thread and with the default threads (the images over 131,072 pixels
# split into bands only with more than one). The two output trees must be equal: the float
# code (Go's amd64 `math.Exp` path ported with `f64::mul_add`, which is a hardware FMA here and a
# libm call on x86_64) is compared with Go's output on amd64. So the Go run happens on an x86_64
# runner (the stages go-run-arm64 and go-arm64-data; the job go-arm64-data of ci.yml writes the
# subset and its Go outputs to ./go-arm64-data), and the parity-arm64 job on an arm64 runner
# downloads them into the build context. The Go run is its own stage because
# the recognizer carries its random generator from one input to the next, so a subset has to be
# run on both sides to be comparable.
FROM go-oracle AS go-run-arm64
COPY --from=model /eng.traineddata /model/eng.traineddata
RUN --mount=type=bind,from=go-inputs,source=/inputs,target=/inputs,rw \
    mkdir /inputs-arm64 && cd /inputs \
    && cp vec-*.nn mut-float-*.mut golden-gray.pgm rnd-000?.pgm /inputs-arm64/ \
    && cp $(ls line-*.pgm | grep -v '~' | head -2) /inputs-arm64/ \
    && ls /inputs-arm64 | wc -l \
    && /out/oracle -model /model/eng.traineddata /inputs-arm64 /go-out-arm64 && ls /go-out-arm64 | wc -l

FROM scratch AS go-arm64-data
COPY --from=go-run-arm64 /inputs-arm64 /inputs-arm64
COPY --from=go-run-arm64 /go-out-arm64 /go-out-arm64
COPY --from=fast-x86-64 /fast-x86-64 /fast-x86-64

# Needs ./go-arm64-data (the output of the go-arm64-data stage), which `COPY . .` brings in.
FROM src AS parity-arm64
COPY --from=model /eng.traineddata /model/eng.traineddata
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-parity-arm64,target=/src/target \
    inp=/src/go-arm64-data/inputs-arm64 go=/src/go-arm64-data/go-out-arm64 \
    && cargo build --locked --release --example oracle \
    && echo "$(ls $inp | wc -l) inputs, $(ls $go | wc -l) outputs" \
    && [ "$(ls $go | wc -l)" -ge 150 ] \
    && for t in 1 0; do \
        echo "oracle -threads $t" \
        && target/release/examples/oracle -threads $t -model /model/eng.traineddata $inp /rust-out-arm64 \
        && [ "$(ls $go | wc -l)" -eq "$(ls /rust-out-arm64 | wc -l)" ] \
        && { diff -rq $go /rust-out-arm64 >/tmp/diff.txt || { head -60 /tmp/diff.txt; diff -r $go /rust-out-arm64 | head -120; exit 1; }; } \
        && rm -rf /rust-out-arm64 || exit 1; \
    done
# The int8 models: the same outputs as the x86_64 build.
COPY --from=model /fast /fast
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-parity-arm64,target=/src/target \
    cargo build --locked --release --example oracle && sh tests/fast/run.sh /fast-arm64 \
    && diff -r go-arm64-data/fast-x86-64 /fast-arm64 \
    && echo "int8: $(ls /fast-arm64/* | grep -c out) outputs equal on aarch64 and x86_64" && rm -rf /fast-arm64

# Fuzzing (fuzz.yml): nightly and cargo-fuzz, with the targets built into the image. The workflow
# runs it with `docker run`, so a BuildKit cache hit cannot skip the fuzzing. The model the
# recognizer targets read is in the image. The fuzz-arm64 job builds this same stage on a native
# arm64 runner.
FROM toolchain AS fuzz-tools
COPY --from=model /eng.traineddata /src/tests/data/eng.traineddata
ENV CADMUS_MODEL=/src/tests/data/eng.traineddata
RUN rustup toolchain install nightly --profile minimal \
    && cargo install cargo-fuzz --locked --version 0.13.1
# The fuzz crate's dependencies are fetched before the source is copied, with stub targets, so a
# source change does not download them again.
COPY Cargo.toml Cargo.lock /src/
COPY tests/fuzz/Cargo.toml tests/fuzz/Cargo.lock /src/tests/fuzz/
RUN mkdir -p src tests/fuzz/fuzz_targets && touch src/lib.rs \
    && for t in $(sed -n 's|^path = "fuzz_targets/\(.*\)\.rs"|\1|p' tests/fuzz/Cargo.toml); do touch tests/fuzz/fuzz_targets/$t.rs; done \
    && cargo fetch --locked --manifest-path tests/fuzz/Cargo.toml

FROM fuzz-tools AS fuzz
COPY . .
RUN cargo +nightly fuzz build --fuzz-dir tests/fuzz

# Benchmark (bench.yml): the Go oracle (-bench) and the Rust bench example in one image, each also
# built for x86-64-v4 (oracle-v4: GOAMD64=v4; bench-v4: the RUSTFLAGS of docs/performance.md, in a
# target dir of its own). The sources are touched first, so a target cache that holds a newer build
# of other sources cannot be taken as up to date.
FROM src AS bench
COPY --from=go-oracle /out/oracle /usr/local/bin/oracle
COPY --from=go-oracle /out/oracle-v4 /usr/local/bin/oracle-v4
COPY --from=model /eng.traineddata /src/tests/data/eng.traineddata
COPY --from=model /fast /src/tests/data/fast
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-bench,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && cargo build --locked --release --example bench && cp target/release/examples/bench /usr/local/bin/bench
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-bench-v4,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && RUSTFLAGS="-C target-cpu=x86-64-v4 -C target-feature=+false-deps-tzcnt,+false-deps-bls" cargo build --locked --release --example bench \
    && cp target/release/examples/bench /usr/local/bin/bench-v4

# PGO and BOLT (pgo.yml, dispatch only; docs/performance.md): cargo-pgo builds the bench example
# instrumented, trains it on the bench inputs, rebuilds it with the profile, and, when BOLT is
# installed, once more through BOLT. The tools are installed before `COPY . .`, so a new commit
# does not install them again. BOLT comes from apt.llvm.org (bookworm has none of its own); if the
# repository or the package is missing the image still builds and the job reports PGO only.
FROM toolchain AS pgo-tools
RUN (rustup component add llvm-tools || rustup component add llvm-tools-preview) \
    && cargo install cargo-pgo --locked
RUN apt-get update && apt-get install -y --no-install-recommends wget gnupg \
    && { wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /usr/share/keyrings/llvm.gpg \
         && echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/bookworm/ llvm-toolchain-bookworm-19 main" > /etc/apt/sources.list.d/llvm.list \
         && apt-get update && apt-get install -y --no-install-recommends bolt-19 libbolt-19-dev \
         && ln -s /usr/lib/llvm-19/bin/llvm-bolt /usr/local/bin/llvm-bolt \
         && ln -s /usr/lib/llvm-19/bin/merge-fdata /usr/local/bin/merge-fdata \
         && ln -s "$(find /usr/lib/llvm-19 -name libbolt_rt_instr.a | head -n 1)" /usr/local/lib/libbolt_rt_instr.a \
         && test -s /usr/local/lib/libbolt_rt_instr.a; } \
    || echo "BOLT is not available: the PGO job reports PGO only"; \
    rm -rf /var/lib/apt/lists/*

# bench (default build), bench-pgo and, when BOLT worked, bench-bolt (PGO then BOLT), all in
# /usr/local/bin with the Go oracle; tests/parity/pgo.sh times them. The profiles of an earlier run
# stay in the cache mount, so they are deleted first. The training runs the bench with 1 thread and
# with the default threads, so both paths are in the PGO profile; the BOLT profile is trained on 1
# thread only.
FROM pgo-tools AS pgo
COPY . .
COPY --from=go-oracle /out/oracle /usr/local/bin/oracle
COPY --from=model /eng.traineddata /src/tests/data/eng.traineddata
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry --mount=type=cache,id=cadmus-rs-target-pgo,sharing=locked,target=/src/target \
    find src examples tests -type f -exec touch {} + \
    && rm -rf target/pgo-profiles target/bolt-profiles && find target -name 'bench-bolt-*' -delete \
    && host=$(rustc -vV | sed -n 's/^host: //p') && bin=target/$host/release/examples/bench \
    && M=tests/data/eng.traineddata \
    && cargo build --locked --release --example bench && cp target/release/examples/bench /usr/local/bin/bench \
    && cargo pgo build -- --locked --example bench \
    && cargo pgo run -- --locked --example bench -- $M tests/data 1 \
    && cargo pgo run -- --locked --example bench -- $M tests/data \
    && cargo pgo optimize build -- --locked --example bench && cp $bin /usr/local/bin/bench-pgo \
    && if command -v llvm-bolt >/dev/null && command -v merge-fdata >/dev/null; then \
         { cargo pgo bolt build --with-pgo -- --locked --example bench \
           && "$(dirname $bin)/bench-bolt-instrumented" $M tests/data 1 >/dev/null \
           && cargo pgo bolt optimize --with-pgo -- --locked --example bench \
           && cp "$(find target -type f -name 'bench-bolt-optimized' | head -n 1)" /usr/local/bin/bench-bolt; } \
         || echo "BOLT failed: the job reports PGO only"; \
       else echo "no BOLT: the job reports PGO only"; fi

# Real-file OCR gate (quality.yml; docs/quality.md). The label, macro and thumbnail pages of the
# OpenSlide public test slides are decoded with tiff-rs (and jpeg-rs) and cut into text-line crops
# once (tests/quality/labels); the Go oracle and examples/oracle.rs then run the same crops and their
# outputs (text, words, confidences, the activations' hash) must be byte-identical
# (tests/quality/gate.sh): with 1 thread, the default threads and, on a CPU with AVX-512, the
# x86-64-v4 build. No secrets: every input is public.
#
# The line cutter, built from its own manifest and lockfile only (tiff-rs, and through it jpeg-rs
# and deflate-rs, are public git dependencies).
FROM toolchain AS quality-labels
COPY tests/quality/labels /labels
RUN cd /labels && cargo build --locked --release \
    && cp target/release/cadmus-quality-labels /usr/local/bin/labels \
    && cd / && rm -rf /labels /usr/local/cargo/git /usr/local/cargo/registry

# The slides: https://openslide.cs.cmu.edu/download/openslide-testdata/, each checked against the
# SHA-256 in that directory's index.json. They are cut in the same RUN and then deleted, so the
# cached layer holds /cut (the crops and labels.log) and not the slides. A failed cut leaves
# /cut/labels.failed, and gate.sh turns that into status 2, with the report still uploaded.
FROM toolchain AS quality-data
COPY --from=quality-labels /usr/local/bin/labels /usr/local/bin/labels
RUN mkdir /data && cd /data && base=https://openslide.cs.cmu.edu/download/openslide-testdata \
    && for e in \
         ed92d5a9f2e86df67640d6f92ce3e231419ce127131697fbbce42ad5e002c8a7:Aperio/CMU-1-Small-Region.svs \
         00a3d54482cd707abf254fe69dccc8d06b8ff757a1663f1290c23418c480eb30:Aperio/CMU-1.svs \
         9a1923cd9bcb260ba4d99d64f8d6e32550648c332ba48817f920662f3a513420:Aperio/CMU-1-JP2K-33005.svs \
         6205ccf75a8fa6c32df7c5c04b7377398971a490fb6b320d50d91f7ba6a0e6fd:Aperio/JP2K-33003-1.svs \
         edf4a1ccf395c7000ae93ad3b44c07d97043810e00be0c1d167dd09bbe436e46:Hamamatsu/CMU-1.ndpi \
         63a3c00fef5215497a9725cf19092a93f7f5ff855ce8561af74b087631831a97:Leica/Leica-1.scn \
         a9037f7d683dc0a95e2e5f33bceee71f0449042e70e6d1421ca580bcd97a023a:Leica/Leica-Fluorescence-1.scn \
         73a7e89bc15576587c3d68e55d9bf92f09690280166240b48ff4b48230b13bcd:Generic-TIFF/CMU-1.tiff \
         6a743d3bbf721a63f1fc2920f41ddcca43571346665114c6827e63efe034a0b0:Philips-TIFF/Philips-4.tiff \
         2eb05cd8f628c36408c3fde09beeeebaaae90181c4f840d5475ec7594bdcbbb6:Ventana/Ventana-1.bif; do \
         sum=${e%%:*} p=${e#*:} && mkdir -p "$(dirname "$p")" \
         && curl -fsSL --connect-timeout 15 --retry 3 -o "$p" "$base/$p" && echo "$sum  $p" | sha256sum -c - || exit 1; \
       done \
    && mkdir -p /cut/crops \
    && { labels /cut/crops \
           /data/Aperio/CMU-1-Small-Region.svs /data/Aperio/CMU-1.svs /data/Aperio/CMU-1-JP2K-33005.svs \
           /data/Aperio/JP2K-33003-1.svs /data/Hamamatsu/CMU-1.ndpi /data/Leica/Leica-1.scn \
           /data/Leica/Leica-Fluorescence-1.scn /data/Generic-TIFF/CMU-1.tiff \
           /data/Philips-TIFF/Philips-4.tiff /data/Ventana/Ventana-1.bif >/cut/labels.log \
         || touch /cut/labels.failed; } \
    && cd / && rm -rf /data

# What stock Tesseract reads in the crops with the int8 model, for the report at the end of the gate.
FROM tesseract AS quality-tesseract
RUN --mount=type=bind,from=quality-data,source=/cut,target=/cut \
    mkdir /tess && for f in /cut/crops/*.pgm; do \
        OMP_THREAD_LIMIT=1 tesseract "$f" stdout --tessdata-dir /fast -l eng --psm 13 -c page_separator= \
            >"/tess/$(basename "$f").txt" 2>/dev/null || echo "tesseract failed on $f"; \
    done; ls /tess | wc -l

# One RUN: the crops are a bind mount of quality-data, and the copy and outputs are deleted at the
# end, so the layer holds only /report. The x86-64-v4 run is added only on a CPU with AVX-512.
# gate.sh takes the slide names for the report only. tests/fast/report.sh adds the int8 model's
# section, which cannot fail the gate.
FROM src AS quality
COPY --from=go-oracle /out/oracle /usr/local/bin/oracle
COPY --from=model /eng.traineddata /model/eng.traineddata
COPY --from=model /fast/eng.traineddata /fast/eng.traineddata
RUN --mount=type=cache,id=cadmus-rs-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=cadmus-rs-target-quality,sharing=locked,target=/src/target \
    --mount=type=bind,from=quality-data,source=/cut,target=/cut \
    --mount=type=bind,from=quality-tesseract,source=/tess,target=/tess \
    find src examples tests -type f -exec touch {} + \
    && cargo build --locked --release --example oracle \
    && RUSTFLAGS="-C target-cpu=x86-64-v4 -C target-feature=+false-deps-tzcnt,+false-deps-bls" CARGO_TARGET_DIR=target/v4 \
       cargo build --locked --release --example oracle \
    && if grep -qw avx512bw /proc/cpuinfo; then export RS_V4=target/v4/release/examples/oracle; fi \
    && sh tests/quality/gate.sh target/release/examples/oracle /model/eng.traineddata /report \
       CMU-1-Small-Region.svs CMU-1.svs CMU-1-JP2K-33005.svs JP2K-33003-1.svs CMU-1.ndpi Leica-1.scn \
       Leica-Fluorescence-1.scn CMU-1.tiff Philips-4.tiff Ventana-1.bif \
    && { sh tests/fast/report.sh target/release/examples/oracle /fast/eng.traineddata /cut/crops /tess \
         >>/report/summary.md || echo "the int8 report failed" >>/report/summary.md; } \
    && cat /report/summary.md | head -40

FROM scratch AS quality-report
COPY --from=quality /report /

# What ci-cache.yml saves for the `test` job: the crate's dependencies and the Tesseract reference.
FROM deps AS ci-warm
COPY --from=tesseract /out /tesseract-out
