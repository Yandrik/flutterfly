import { h } from "./util";

/** What the blind vision-model judge said about a world's best organism. */
export interface VlmVerdict {
  /** The caption without its score tag; may be empty. */
  text: string;
  /** Forced choices that picked the butterfly; null when the caption carries no scores. */
  butterflyHits: number | null;
  butterflyTotal: number | null;
  /** Points from head-to-head comparisons; null when no rounds were played. */
  duelPoints: number | null;
  duelTotal: number | null;
}

// Written by evaluator/src/flutterfly_eval/vlm_judge.py, e.g. "A moth. [butterfly 2/2, duels 2.5/3]".
const SCORES =
  /\s*\[butterfly\s+(\d+)\s*\/\s*(\d+)(?:\s*,\s*duels\s+(\d+(?:\.\d+)?)\s*\/\s*(\d+))?\s*\]\s*$/i;

/** Splits a `vlm_caption` into prose and scores. Returns null when there is no verdict at all. */
export function parseVlmVerdict(caption: string | null | undefined): VlmVerdict | null {
  const full = caption?.trim();
  if (!full) return null;
  const match = SCORES.exec(full);
  const num = (s: string | undefined) => (s === undefined ? null : Number(s));
  return {
    text: match ? full.slice(0, match.index).trim() : full,
    butterflyHits: num(match?.[1]),
    butterflyTotal: num(match?.[2]),
    duelPoints: num(match?.[3]),
    duelTotal: num(match?.[4]),
  };
}

/** Compact score pills: emerald for a clear win, amber for a mixed result, grey for none. */
export function vlmPills(verdict: VlmVerdict): HTMLElement[] {
  const { butterflyHits: hits, butterflyTotal: total, duelPoints: points, duelTotal: duels } = verdict;
  const pill = (label: string, title: string, tone: string) =>
    h("span", { class: `pill ${tone}`, title }, label);
  if (hits === null || total === null) {
    return [pill("VLM", "Captioned by the vision model, without scores", "")];
  }
  const pills = [
    pill(
      `VLM ${hits}/${total}`,
      `Picked the butterfly in ${hits} of ${total} blind multiple-choice questions`,
      tone(hits, total, 1),
    ),
  ];
  if (points !== null && duels) {
    pills.push(
      pill(
        `${points}/${duels} duels`,
        `Scored ${points} of ${duels} in head-to-head comparisons with other discoveries`,
        tone(points, duels, 0.6),
      ),
    );
  }
  return pills;
}

/** `clear` is the share of points that counts as a clear win. */
const tone = (points: number, total: number, clear: number): string =>
  points <= 0 ? "" : points / total >= clear ? "pill-good" : "pill-mixed";
