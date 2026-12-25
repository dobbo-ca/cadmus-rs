#!/bin/sh
# tesseract.sh <models> <lines> <fra.txt> <out>: writes the line images the int8 models are tested
# on and what stock Tesseract reads in them with the same tessdata_fast model. <out>/<arm>/<n> has
# .pgm, .gt.txt (the text it was rendered from) and .psm13.txt (`tesseract --psm 13`), as
# tests/data/lines does. The arms h36 and native are copied from <lines>; fra is rendered here, a
# line of <fra.txt> per image. Run by the `tesseract` stage of .github/ci/Dockerfile.
set -eu
export LC_ALL=C.UTF-8 OMP_THREAD_LIMIT=1
models=$1 lines=$2 fra=$3 out=$4
mkdir -p "$out/fra"
n=0
while IFS= read -r text; do
	n=$((n + 1))
	f=$out/fra/$(printf %04d "$n")
	printf '%s\n' "$text" >"$f.gt.txt"
	magick -background white -fill black -font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf \
		-pointsize 48 "label:$text" -bordercolor white -border 12 -colorspace Gray -depth 8 \
		"$f.pgm" </dev/null
done <"$fra"
for arm in h36 native; do
	mkdir "$out/$arm"
	cp "$lines/$arm/"*.pgm "$lines/$arm/"*.gt.txt "$out/$arm/"
done
for arm in h36 native fra; do
	lang=eng
	[ "$arm" != fra ] || lang=fra
	for f in "$out/$arm/"*.pgm; do
		tesseract "$f" stdout --tessdata-dir "$models" -l "$lang" --psm 13 -c page_separator= \
			>"${f%.pgm}.psm13.txt"
		echo "$arm/$(basename "$f"): $(cat "${f%.pgm}.psm13.txt")"
	done
done
