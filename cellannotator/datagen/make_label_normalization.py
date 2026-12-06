"""Derive eval/data/label_normalization.tsv from the vendored ontology.

Rule species_twin: a term named "X, human" is merged into its is_a ancestor named exactly "X". Every item
is human, so the suffix says nothing the data can show. A ", human" term with no such ancestor is kept
(for example "CD16-positive, CD56-dim natural killer cell, human", the only term for that subtype).
Rule lobule_zonation: a term that places a liver cell in a zone of the lobule is merged into its one is_a
parent. The zone is a position, and annotators assign it from spatial context more than from markers.

Usage: python -I make_label_normalization.py [--check]
Writes the table, or with --check exits 1 if the vendored table differs from what the rules give.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import ontology as CL  # noqa: E402

SPECIES_SUFFIX = ", human"
LOBULE_ZONATION = ["CL:0019026",  # periportal region hepatocyte
                   "CL:0019028",  # midzonal region hepatocyte
                   "CL:0019029",  # centrilobular region hepatocyte
                   "CL:0019021",  # endothelial cell of periportal hepatic sinusoid
                   "CL:0019022"]  # endothelial cell of pericentral hepatic sinusoid
HEADER_COMMENT = [
    f"# Label normalization for CellAnnotator, derived from {CL.DATA_VERSION} by",
    "# datagen/make_label_normalization.py. A gold label or a prediction in from_id is read as to_id.",
]


def derive():
    """[(from_id, to_id, rule)] sorted by from_id."""
    by_name = {}
    for t in CL.TERMS:
        if CL.is_valid(t):
            by_name.setdefault(CL.label(t), []).append(t)
    rows = []
    for t in CL.TERMS:
        if not CL.is_valid(t) or not CL.label(t).endswith(SPECIES_SUFFIX):
            continue
        twins = [x for x in by_name.get(CL.label(t)[:-len(SPECIES_SUFFIX)], []) if x in CL.raw_ancestors(t)]
        if len(twins) > 1:
            raise SystemExit(f"{t}: more than one ancestor named like it without the suffix: {twins}")
        if twins:
            rows.append((t, twins[0], "species_twin"))
    for t in LOBULE_ZONATION:
        ps = sorted(p for p in CL.TERMS[t]["parents"] if CL.is_valid(p))
        if len(ps) != 1:
            raise SystemExit(f"{t}: lobule_zonation needs exactly one is_a parent, found {ps}")
        rows.append((t, ps[0], "lobule_zonation"))
    return sorted(rows)


def render(rows):
    lines = HEADER_COMMENT + ["\t".join(CL.NORMALIZATION_COLUMNS)]
    lines += ["\t".join([s, CL.label(s), d, CL.label(d), rule]) for s, d, rule in rows]
    return "\n".join(lines) + "\n"


def main():
    text = render(derive())
    if "--check" in sys.argv[1:]:
        if CL.NORMALIZATION_TSV.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{CL.NORMALIZATION_TSV} differs from the rules; run without --check to rewrite it")
        print(f"ok: {len(CL.NORMALIZATION)} rows match the rules")
        return
    CL.NORMALIZATION_TSV.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
