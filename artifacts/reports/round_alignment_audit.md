# Round-alignment audit

Gold state/action is recomputed after each retrieval round from the documents visible by that round. Missing becomes sufficient once all support is visible; outdated becomes sufficient once fresh evidence is visible; conflict requires both the supported and conflicting claims; absent support becomes unanswerable only after no support remains in the accessible pool.

| Backbone | Questions | Round instances | Questions with transition | State-instance counts |
|---|---:|---:|---:|---|
| DeepSeek-v3.2 | 240 | 362 | 42 | sufficient=103, missing=40, conflicting=46, unanswerable=72, underspecified=61, outdated=40 |
| DeepSeek-v3 | 240 | 338 | 31 | unanswerable=73, missing=40, sufficient=88, conflicting=46, underspecified=51, outdated=40 |

## Transitions

- **DeepSeek-v3.2:** missing -> sufficient: 25, outdated -> sufficient: 17
- **DeepSeek-v3:** missing -> sufficient: 19, outdated -> sufficient: 12
