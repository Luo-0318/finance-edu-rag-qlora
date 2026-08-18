# Four-group ablation evaluation report

Content metrics are calculated from the answer body only. Appended source URLs and citation-audit text are excluded.

| Group | Required-point recall | Numeric-fact recall | ROUGE-L | Route accuracy | Doc Recall@K | Page Recall@K (±1) | Model citation | Source panel | Auto pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 37.00% | 25.70% | 11.82% | — | — | — | — | — | 8.00% |
| B | 32.25% | 17.36% | 27.42% | — | — | — | — | — | 2.00% |
| C | 68.92% | 89.37% | 38.01% | — | 100.00% | 100.00% | 54.76% | — | 21.00% |
| D | 81.67% | 91.24% | 35.96% | 100.00% | 100.00% | 100.00% | 78.57% | 100.00% | 52.00% |

## Failure counts

- **A:** missing_required_points: 87, numeric_fact_mismatch: 35, refusal_boundary_error: 12
- **B:** missing_required_points: 93, numeric_fact_mismatch: 36, refusal_boundary_error: 5
- **C:** missing_citation: 19, missing_required_points: 58, numeric_fact_mismatch: 9, refusal_boundary_error: 3
- **D:** missing_citation: 9, missing_required_points: 38, numeric_fact_mismatch: 8

## Interpretation

- A→B isolates the finance-education LoRA effect.
- B→C isolates RAG under the gold route.
- C→D measures the full-system additions: automatic routing, safety handling, deterministic calculation, quality gate, and source panel.
- Automatic scores support comparison but do not replace manual review. Review `failure_analysis.csv`, especially numeric, safety, route, and citation failures.
