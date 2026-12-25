#!/bin/sh
# Times the tessdata_best (float) and tessdata_fast (int8) models, which are different networks (the
# fast ones are smaller), so the ratio is not the gain of int8 arithmetic alone. Uses examples/bench.rs on one thread, on the
# same line corpus, and prints a table per language. Exits non-zero, after both tables, if int8 is
# slower on a `forward_*` class. Run by bench.yml.
set -e
rc=0
tab=$(printf '\t')
for lang in eng fra; do
	for m in "${lang}_best" "$lang"; do
		bench "tests/data/fast/$m.traineddata" tests/data 1 >"/tmp/$m.out"
		grep -E '^(forward|beam|recognize)_' "/tmp/$m.out" | sort >"/tmp/$m.tsv"
		[ "$(wc -l <"/tmp/$m.tsv")" -ge 8 ]
	done
	echo "#### fast model against best model, one thread: $lang"
	echo
	echo '| class | best (float) ms | fast (int8) ms | fast / best |'
	echo '|---|---|---|---|'
	join -t "$tab" "/tmp/${lang}_best.tsv" "/tmp/$lang.tsv" | awk -F'\t' '
{ printf "| %s | %.3f | %.3f | %.2fx |\n", $1, $2, $3, $3 / $2 }
/^forward_/ && $3 > $2 { bad = 1 }
END { exit bad }' || rc=1
	echo
done
exit $rc
