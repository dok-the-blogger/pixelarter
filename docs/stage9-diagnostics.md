# Selective restoration checks

Use a Lab cache built with strokes enabled on the same registered models. The diagnostic reads raw RGB predictions for the clean and gap inputs and never launches a model. It does not need a GPU. It stops if a prediction is missing, malformed, or associated with a different input key. The usual generation procedure and scores in strokes-v1 are unchanged.

```sh
python -m pixelarter.lab.stage9_diagnostics "$LAB" "$CANDIDATE" \
  --baseline "$BASELINE" --batch-size 16 \
  --suite "$FULL_SUITE" --expected-strokes-sha256 "$STROKES_DIGEST" > comparison.json
```

Use the complete paired manifest and the strokes SHA-256 from its reference report. A minimal run with only the clean case and strokes may reuse those input keys. Its own manifest fingerprint differs, so use the full suite for comparison. Omit --baseline for a single model. Cascades require the corresponding LabRunner version, all upstream entries and explicit weight digests. The cache reader delegates key construction to the installed runner. Use separate cache roots for different devices or precision settings because those settings are absent from the existing key.

## Reading the JSON

- **gaps** groups 3, 4 and 5 pixel deletions by length and type. Interior gaps have a faint trace. Boundary gaps take the adjacent colour from one side. The whole-line score requires both original anchors and the entire interior after palette projection. Inner hits, broken anchors and movement toward the target in raw RGB are reported separately. The palette presence check refers only to the final evaluation palette. It says nothing about internal palette proposals.
- **openings** checks unchanged targets. Dotted and dashed openings use the original detector with extended lengths. Additional probes cover a narrow channel between parallel lines and a uniform one-sided void along a two-colour boundary. A changed void, a partial intrusion of the stroke colour, a fully filled interior and a full join with intact anchors are different outcomes. These geometric probes can overlap and do not establish the artist's intent. Review suspect locations at native scale.
- **decision** counts visible pixels with any raw RGB error, projected errors, and pixels a raw mismatch would mark for editing despite a correct palette decision. The target palette is used only during evaluation. Log the corresponding quantities on training examples before deciding how to supervise a gate.
- **paired** compares both predictions on exactly the same grids. Repaired and damaged refer to all visible pixels. Event gains and losses on corruptions require the complete line. On clean controls they measure preservation of the interior of the opening. Report both wins and regressions per work, in addition to the totals.

For a smoke check, set the two aliases equal. All four paired change counts must be zero in each work. A successful smoke check says nothing about the quality of a new checkpoint.
