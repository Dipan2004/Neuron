// Compiled in CI against types generated from schemas/openapi.bundled.json. Proves the contract yields typed unions.
import type { components, paths } from "./api";
type Event = components["schemas"]["Event"];
type Frame = components["schemas"]["WsFrame"];
export function loss(f: Frame): number | null {
  if (f.kind === "resync") return f.last_seq;
  const e: Event = f.event;
  if (e.type === "training.metrics") return e.payload.train_loss;
  if (e.type === "control.completed") { const o: "done" | "failed" | "abandoned" = e.payload.outcome; return o.length; }
  // @ts-expect-error payload of other events has no train_loss
  e.payload.train_loss;
  return null;
}
type Cmd = paths["/runs/{run_id}/commands"]["post"]["requestBody"]["content"]["application/json"];
export const c: Cmd = { v: 1, cmd_id: "01JFBZ8Q6R5M7T9V1W3X5Y7Z01", run_id: "run_001", attempt: 1, command: "stop", args: { checkpoint: true }, issued_at: "2026-12-18T10:00:00Z" };
// @ts-expect-error unknown command
export const bad: Cmd = { ...c, command: "kill" };
