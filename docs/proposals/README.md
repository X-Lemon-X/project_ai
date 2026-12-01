# Proposals

Numbered design notes for things we have not built yet. Number them in order
and don't reuse a number.

Status values: `draft` (being discussed) · `accepted` (we will do it) ·
`done` (implemented, facts moved to `knowledge/`) · `rejected` · `superseded by NNNN`.

| # | Title | Status |
|---|---|---|
| [0001](0001-point-mass-control.md) | Point-mass control model | draft |
| [0002](0002-dataset-generation.md) | Dataset generation | draft |
| [0003](0003-lidar-verification.md) | LIDAR for verification | draft |
| [0004](0004-sequence-training.md) | Sequence training | draft |
| [0005](0005-control-vector.md) | Control vector | draft |
| [0006](0006-pipeline.md) | Pipeline: data gathering → training (local / Colab) | draft |
| [0007](0007-closed-loop-fixes.md) | Closed-loop failures: what to change next | draft |
| [0008](0008-expert-planned-sampling.md) | Expert-planned sampling: hot spots, sequences, a view-aware expert | accepted |
| [0009](0009-right-lane-pull.md) | Right-lane pull in the expert (against the shoulder drift) | draft |
| [0010](0010-road-centre-pull.md) | Road-centre pull in the expert, with an open-road gate | accepted |

## Template

```markdown
# NNNN Title

Status: draft · Date: YYYY-MM-DD

## Problem
What we need and why.

## Proposal
What we would build. Concrete enough to start coding.

## Alternatives
Other options and why we didn't pick them.

## Open questions
Link to entries in ../open-questions.md.
```
