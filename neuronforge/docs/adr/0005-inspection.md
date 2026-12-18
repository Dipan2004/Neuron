# ADR-0005: Inspection
Status: accepted, with amendment D

Inspections run in a separate, resource-limited process against a checkpoint, never live weights. A request names one of:

- `latest`: newest complete checkpoint.
- `step`: that exact checkpoint.
- `fresh` with `max_age_steps`: reuse a checkpoint that recent, otherwise publish `checkpoint_now` and wait for its `checkpoint.saved`. If the run is not active or the wait times out, the result is `rejected` with a reason. It never silently falls back to older weights.

**Change from the earlier draft.** That event schema had `inspection.requested` and `inspection.completed` in `events.jsonl`. This contradicts amendment E: an inspection worker is not the event writer, and a finished run has no writer at all. Both are removed. Inspections now live in `inspections/<id>/request.json` and `result.json`.
