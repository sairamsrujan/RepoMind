# Architecture and UML diagrams

These editable SVG files can be opened in a browser or inserted into a report
or presentation. No diagram generator is required.

[Plain classroom versions](classroom/README.md) use conventional black-and-white
notation. The folder includes eight SVGs, an editable diagrams.net file, and a
[comparison page](classroom/index.html).

| File | Size | Purpose |
|---|---|---|
| [architecture.svg](architecture.svg) | 854 × 676 | README system overview |
| [architecture-slide.svg](architecture-slide.svg) | 1280 × 720 | System overview for slides |
| [architecture-a4.svg](architecture-a4.svg) | 900 × 1280 | Portrait report overview |
| [pipeline-slide.svg](pipeline-slide.svg) | 1280 × 720 | End-to-end pipeline flowchart |
| [pipeline-detailed.svg](pipeline-detailed.svg) | 1180 × 2210 | Pipeline modules, models, and stages |
| [use-case.svg](use-case.svg) | SVG viewBox | User actions and conditional refusal |
| [class-diagram.svg](class-diagram.svg) | SVG viewBox | Selected classes and relationships |
| [sequence-query.svg](sequence-query.svg) | SVG viewBox | Query, verification, and optional bounded retry |
| [activity.svg](activity.svg) | SVG viewBox | Index/reuse and query control flow |
| [state-indexing.svg](state-indexing.svg) | SVG viewBox | Background job progress and failure states |
| [component.svg](component.svg) | SVG viewBox | Module boundaries and evaluation isolation |

The diagrams simplify implementation details. The class diagram is not an
exhaustive API reference; the state diagram describes `job_status.json` progress,
which differs from the manifest lifecycle status. Retry and graph expansion are
optional. Relationship links derived from text or release timing are heuristics.
“Refusal” branches summarize the absence of a verified explanation; neutral NLI
can instead show source excerpts. The classroom pipeline makes that distinction explicit.

## Maintenance

After changing the pipeline, compare the diagrams with `query_pipeline.py`,
`jobs/runner.py`, and the affected modules. Validate SVG XML with:

```bash
python scripts/audit_project.py
```

Open every affected diagram in a browser and inspect it at readable size. Check
text overlap, text extending outside boxes, arrow endpoints, and connector
visibility. Draw connectors crossing opaque section backgrounds after those
backgrounds so they remain visible. XML comments cannot contain `--`.

See the [project audit](../PROJECT_AUDIT.md) for the validation scope and known
implementation limitations.
