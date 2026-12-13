// Dev fixture behind `?materialsFixture`: the tree of seed 42 and a made-up economy that slowly
// discovers it, so the crafting panel, charts, toasts and inspector can be worked on without an
// engine that fills the materials telemetry. Not loaded otherwise (dynamic import in main.ts).
import type { CraftingPanel } from "./crafting";
import { FIXTURE_TREE } from "./fixtures/crafting-tree";
import type { Inspector } from "./inspector";
import type { MaterialsState } from "./materials";
import type { MaterialsTelemetry } from "./protocol";

const TICKS_PER_STEP = 40;
const STEP_MS = 200;
const POP = 180_000;

export function startFixture(state: MaterialsState, panel: CraftingPanel, inspector: Inspector): void {
  const tree = FIXTURE_TREE;
  state.setTree(tree);
  panel.setOpen(true);
  const n = tree.items.length;
  const crafted = new Array<number>(n).fill(0);
  const firstTick: (number | null)[] = new Array(n).fill(null);
  let tick = 0;
  let rng = 1;
  const rand = () => ((rng = (rng * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);

  const step = () => {
    tick += TICKS_PER_STEP;
    // Tier t opens up after about 1500 · t² ticks.
    for (const item of tree.items) {
      if (item.kind !== "material") continue;
      const open = tick > 1500 * item.tier * item.tier + item.id * 40;
      if (open && item.inputs.every((i) => tree.items[i]!.kind === "mineral" || firstTick[i] != null)) {
        if (firstTick[item.id] == null) firstTick[item.id] = tick;
        crafted[item.id]! += Math.floor(rand() * 12 / item.tier);
      }
    }
    const held = tree.items.map((i) => (i.kind === "mineral" ? 400 + 300 * rand() : firstTick[i.id] != null ? 30 + crafted[i.id]! * 0.08 : 0));
    const ground = tree.items.map((i) => (i.kind === "mineral" ? 2000 * i.abundance * (0.8 + 0.4 * rand()) : held[i.id]! * 0.2));
    const capable = tree.items.map((i) => (i.kind === "mineral" ? 0 : Math.round(POP * 0.04 ** Math.min(i.tier, 4) * (firstTick[i.id] != null ? 3 : 1))));
    const discovered = firstTick.filter((t) => t != null).length;
    const deepest = tree.items.reduce((d, i) => (firstTick[i.id] != null ? Math.max(d, i.tier) : d), 0);
    const share = Math.min(0.3, discovered * 0.012 + 0.01 * rand());
    const bonus = 120 * share;
    const m: MaterialsTelemetry = {
      held,
      ground,
      crafted: crafted.slice(),
      capable,
      first_tick: firstTick.slice(),
      crafts_per_tick: discovered * 1.7 * rand(),
      handovers_per_tick: 40 * rand(),
      handovers_kin_per_tick: 25 * rand(),
      material_energy_share: share,
      supply_factor: 1 - share,
      deepest_tier: deepest,
      discovered,
      ledger: {
        field_injected: 120 * (1 - share),
        pellets_spawned: 8,
        material_bonus: bonus,
        uptake: 90,
        meals: 8,
        predation: 2,
        lysis: 3,
        cost_basal: 55,
        cost_enzyme: 6,
        cost_motor: 18,
        cost_emit: 9,
        cost_adhesion: 0,
        cost_divide: 12,
        cost_craft: bonus * 0.2,
        field_decay: 30 * (0.9 + 0.2 * rand()),
        pellet_decay: 1.5,
      },
    };
    const found = state.update(m, tick, POP);
    if (found.length) console.info("fixture: discovered", found.map((i) => i.name).join(", "));
  };
  for (let i = 0; i < 160; i++) step();
  window.setInterval(step, STEP_MS);

  if (new URLSearchParams(location.search).get("materialsFixture") === "inspect") {
    inspector.open(window.innerWidth / 2, 120);
    inspector.show({
      type: "cell_inspect",
      slot_id: 1234,
      alive: true,
      lineage_id: 77,
      pos: [100, 200],
      vel: [0.1, 0.05],
      polarity: [1, 0],
      energy: 1.4,
      age: 512,
      affinity: [0.2, -0.4, 0.7],
      target_density: 0.8,
      hidden: [0.3, -0.2, 0.9, -0.8, 0.1, 0, 0.5, -0.6],
      materials: {
        slots: [{ id: 3, amount: 2.5 }, { id: 8, amount: 1.25 }, null, { id: 9, amount: 0.5 }],
        enzymes: (tree.items[10]!.require | 0x11) >>> 0,
        exchange: 0.6,
        selected_slot: 1,
      },
    });
  }
}
