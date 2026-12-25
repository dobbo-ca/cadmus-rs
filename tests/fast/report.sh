#!/bin/sh
# report.sh <rust-oracle> <model> <crops> <tesseract-texts>: runs the int8 <model> on the quality
# gate's crops and prints how its text compares with what stock Tesseract read in them with the same
# model (<crop>.txt). A report, not a gate. Run by the `quality` stage of .github/ci/Dockerfile.
set -eu
out=$(mktemp -d)
"$1" -model "$2" "$3" "$out/rs" 2>/dev/null
echo
echo "### tessdata_fast (int8): cadmus-rs vs stock Tesseract on the same crops (report only)"
echo
perl -e '
	my ($rs, $tess) = @ARGV;
	sub dist {
		my ($s, $t) = @_;
		my @p = (0 .. length $t);
		for my $i (1 .. length $s) {
			my @c = ($i);
			for my $j (1 .. length $t) {
				my $v = $p[$j - 1] + (substr($s, $i - 1, 1) ne substr($t, $j - 1, 1));
				$v = $p[$j] + 1 if $p[$j] + 1 < $v;
				$v = $c[$j - 1] + 1 if $c[$j - 1] + 1 < $v;
				push @c, $v;
			}
			@p = @c;
		}
		return $p[-1];
	}
	my ($n, $same, $edits, $chars, @rows) = (0, 0, 0, 0);
	for my $f (sort glob("$tess/*.txt")) {
		my ($name) = $f =~ m{([^/]+)\.txt$};
		open(my $h, "<:encoding(UTF-8)", $f) or die;
		my $want = do { local $/; <$h> } // "";
		$want =~ s/\s+\z//;
		my $got = "(no output)";
		if (open(my $o, "<", "$rs/$name.out")) {
			while (<$o>) { $got = pack("H*", $1) if /^recognize: text=([0-9a-f]*) /; }
		}
		utf8::decode($got);
		$n++; $chars += length $want;
		if ($got eq $want) { $same++; next; }
		$edits += dist($want, $got);
		push @rows, "| $name | " . join(" | ", map { s/[\x00-\x1f`|]/ /gr } $want, $got) . " |\n";
	}
	binmode(STDOUT, ":encoding(UTF-8)");
	printf "%d of %d crops equal, %d edits over %d characters\n\n", $same, $n, $edits, $chars;
	print "| crop | Tesseract | cadmus-rs |\n|---|---|---|\n", @rows;
' "$out/rs" "$4"
rm -rf "$out"
