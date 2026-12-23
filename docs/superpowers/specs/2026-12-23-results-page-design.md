# Results page design (GitHub Pages)

Status: approved in conversation 2026-12-23 (user: "you make sense for the results stuff, we would need this yes"; GitHub Pages enabled on main /docs).

## Intent
A public page linked from the paper and the README for a reader who wants to check the claim themselves (a reviewer, or a researcher deciding whether to trust it). It must make the holistic reading obvious: results are never shown by top1 alone.

## Goals
1. A 30-second summary of the finding that holds across all four metrics, with links to the paper (placeholder until it exists) and the code.
2. An explorer: choose split (easy = struct, strict = namefam20), smell space (pom, iso), method (model alone, wproc; with spelling, ridge_concat) and name subset (all, common). It shows FOUR small charts side by side, one per metric (top1, top5, rank_pct, nn_jaccard), score against model size (0.5B, 1.5B, 3B, 7B, 14B pending), with same-method reference lines (spelling, fingerprints) and random-weight points, plus a table of every model and baseline with mean ± sd over splits.
3. The agreement grid (contrast x target x metric, + / - / 0), with a click or hover showing the mean, both 95% CIs and splits-better count. Pre-registered rows are visibly marked as such; everything else is labelled descriptive.
4. A stage 1 variants table (last token, instruct, MiniLM, systematic-name spelling, ID-only floor) on all four metrics.
5. A plain-language glossary: each metric (with chance and direction), each split, each baseline, pom vs iso (pom is computed from structure).
6. A download link for the aggregated numbers as CSV.

## Non-goals
- Per-molecule lookup ("type a molecule, see what each model retrieves"): later, if wanted.
- A server, notebook or anything the reader must install or run.

## Anti-goals (a technically working page that fails)
- Any view that defaults to or highlights top1 alone.
- Mixing methods on one chart (ridge and wproc numbers are not comparable).
- Wording stronger than the reports (for example "LLMs know smell").
- Hand-typed numbers.

## Constraints
- Every number comes from the repo's result files through a generator script; regenerating after the 14B updates the page with no code change (14B shows pending until then).
- Same aggregation as the reports (struct s1..s4, namefam20 s0..s19, wproc k=256, named-molecule subset for baselines; CIs from s1f_stats.paired_delta, reusing the s2_report results dict, not recomputed differently).
- One self-contained static file `docs/index.html` (data embedded as JSON), plus `docs/results.csv` and `docs/.nojekyll`. No CDN or third-party scripts, no trackers, no external fonts.
- Light and dark mode; colour is never the only carrier of meaning; keyboard reachable controls; table view of every chart.
- No em dashes; no personal paths or personal data.

## Approaches considered
1. Generated static HTML with inline SVG charts drawn by a small vanilla script (chosen): no dependencies, works forever on Pages, cheapest to maintain.
2. Plotly or another charting library exported to HTML: nicer defaults but a large bundled dependency or a CDN call.
3. Live app (Streamlit and similar) or a notebook: needs a server or the reader's setup; rejected.

## Decided (controller's calls, stated to the user)
- Generator: `src/build_site.py` (reads `results/v2/s2/*_perquery.parquet`, the stage 1 per-query files, `results/v2/s2_best_layers.json`, and calls the s2_report and s1f_report builders for contrast results) writes `docs/index.html`, `docs/results.csv`, `docs/.nojekyll`.
- Four small-multiple charts per view (one per metric) rather than a metric toggle, so all metrics are always visible.
- The summary text is written by hand but every number in it is filled in by the generator from the data, and it is reviewed against the reports.
- Visual design follows the dataviz skill (validated palette, thin marks, recessive axes, hover tooltips, legend, table view).

## Left to the builder
Layout details, exact palette (validated), tooltip styling, the CSV's column order, and test structure.
