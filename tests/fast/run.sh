#!/bin/sh
# run.sh <out>: runs examples/oracle.rs with each int8 model of /fast on the h36 line images, for
# the comparison of the x86_64 and aarch64 builds (.github/ci/Dockerfile).
set -eu
in=$(mktemp -d)
for f in tests/data/lines/h36/*.pgm; do
	# The oracle runs the recognizer on names that start with `line-`.
	cp "$f" "$in/line-$(basename "$f")"
done
mkdir "$1"
for lang in eng fra; do
	target/release/examples/oracle -model "/fast/$lang.traineddata" "$in" "$1/$lang"
	[ "$(grep -l '^forward: [0-9]' "$1/$lang/"*.out | wc -l)" -eq "$(ls "$in" | wc -l)" ]
done
rm -rf "$in"
