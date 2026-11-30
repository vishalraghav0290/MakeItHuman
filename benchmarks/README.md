# Comparing drafts

Run the replay from the repository root after installing the project.

```sh
python -m src.evaluation benchmarks/examples.jsonl > run.json
```

The eight fixed examples are synthetic regression cases. They include measurements, uncertainty, a direct quotation, citations and a heading. They can reveal rewriting bugs. They cannot estimate authorship accuracy or the behavior of a commercial detector.

## Using your own cases

Supply one JSON object per line. Each needs a unique `id` and a `source` string. Supply a `rewrite` string to evaluate an existing draft. Omitting that field runs the local rewriter on each blank-line-separated paragraph. For a document-level external report, use the full text of the corresponding document in that row. Avoid pairing a paragraph with a report for the entire paper.

The resulting JSON includes both drafts, exact SHA-256 hashes of their UTF-8 text, local style points and changes to numbers, citation-like strings and double-quoted passages. Missing or added markers are a cue for manual review. A passing marker check cannot tell whether a rewrite attributed a result to the wrong group, changed a unit, or reversed a conclusion. A style score of zero differs from the null emitted for excluded text.

Freeze your evaluation papers before editing the rules, and keep every version of one paper in the same split. Use a separate development set to choose changes. Once you have used an evaluation failure to tune the engine, reserve fresh papers for the next independent measurement.

## Comparing saved external reports

Use one JSON Lines row per draft scored by an external service. The following fictional record is a format example. Replace the placeholder hash with the hash from the matching draft in `run.json`.

```json
{"id":"queue-latency","stage":"source","sha256":"COPY_THE_EXACT_DRAFT_HASH","detector":"Example checker","version":"2026-11 release","metric":"flagged text share","scale":"percent","value":32,"report_ref":"local-report-001"}
```

Use `source` or `rewrite` for `stage`. Supply the report's own metric name, a detector version (or a dated, explicitly unknown version), and a report identifier you can trace. Supported scales are `percent` from 0 to 100 and `fraction` from 0 to 1. For a suppressed or unavailable number, enter `null`. Enter 0 only when the report explicitly supplies zero. For unscored drafts, omit the row.

```sh
python -m src.evaluation benchmarks/examples.jsonl --external external.jsonl > comparison.json
```

The report groups observations by detector, version, metric and scale. A mean change is the rewritten score minus the source score, computed only on cases with both numbers. Each group reports both coverage counts and the paired denominator. The original scales are preserved, so values from different groups should be interpreted separately. The comparison uses local files and does not send drafts to the services.
