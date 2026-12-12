# NEW — Cell Connections & Specialization (spec.md v0.4 addendum)

## Important
- Always use the rules of biology as a baseline and try to generalize them as much as possible.
- Do NOT just connect cells with "superglue" — there needs to be an actual mechanism behind that that does it.
  Concretely: no hard-coded "if distance < r then snap together". Every connection must be
  (1) *expressed* by a cell as a heritable + regulatable phenotype, (2) *matched* against a
  partner's expressed phenotype, and (3) *maintained* by an ongoing energy/ligand cost.
  Remove the mechanism and the bond stops — bonds are never free and never permanent by decree.

---

## 1. Cell connections

### 1.1 Biological baseline (what we generalize)

Real cell–cell adhesion and junctions work through **complementary surface molecules that must be
expressed by BOTH partners and actively maintained**:

| Real mechanism | Key properties to generalize |
|---|---|
| **Cadherin adhesion** (E-, N-, P-cadherin) | Homophilic binding: E-cadherin binds E-cadherin, not N-cadherin. Strength ∝ expression level. Calcium-dependent — adhesion fails in low-Ca²⁺ environments. The cadherin *type* is cell-type specific; the **cadherin code** determines who sticks to whom. |
| **Selectins / lectin–glycan bonds** | Transient, catch-bond-like: bond lifetime *increases* under force (leukocyte rolling). Generalizes to "adhesion that strengthens under mechanical load" rather than weakening. |
| **Immunological synapse / TCR–pMHC** | Recognition is *conditional*: engagement only when the peptide matches the receptor. Generalizes to "contact only becomes a bond if a signal condition holds" (e.g. only in presence of a morphogen). |
| **Plasmodesmata / gap junctions** | Once adhered, cells can open a *channel* (shared material/signals). Adhesion is a prerequisite for connection; connection is a separate, costlier phenotype. |
| **Tight junctions** | Adhesion belts that additionally create a *barrier* (compartmentalization). Generalizes to "connected groups gain enclosure/seclusion benefits". |
| **Desmosomes** | Strong, stress-bearing adhesion in tissues under mechanical load. Generalizes to "adhesion strength that scales with local tension/density". |
| **Biofilm EPS matrix** | Cells secrete a shared matrix that glues a community *without* direct receptor matching — cost paid in secreted product. Generalizes to "indirect adhesion via a secreted field" as an alternative to direct protein matching. |

Unifying rules extracted from the biology:
1. **Specificity:** adhesion requires phenotype *compatibility*, not mere proximity.
2. **Mutual expression:** both sides must express the matching protein (or one side the receptor
   for the other's ligand).
3. **Maintenance cost:** adhesion is not free — receptor turnover, calcium, ATP. Stop paying and
   the bond decays (bonds have a half-life).
4. **Conditional gating:** some bonds only form under environmental conditions (Ca²⁺, signal
   molecule, mechanical load) — this is what makes adhesion *regulatable* and therefore evolvable.
5. **Hierarchy:** adhesion ⊂ junction ⊂ barrier; stronger phenotypes build on weaker ones.

### 1.2 Proposed mechanism for the simulation

All of the above fits into the existing pipeline with **no pairwise O(k²) pass** — adhesion is
resolved through fields, exactly like every other interaction in yannik.

#### A. Expressed surface-protein phenotypes (the "adhesion code")

Extend the per-cell heritable state (currently `traits: vec2<u32>` = affinity₃ + μ) with a small
**adhesion genotype**: `adh: u32` packing **4 snorm8 protein channels** (A₀..A₃), each ∈ [−1, 1],
inherited and mutated at division like affinity. The packed value is the *baseline* expression,
modulated by the RNN (see C).

- Channels are **homophilic**: bond strength between cells i, j on channel k is
  `s_k = min(expr_i[k], expr_j[k])` (both must express; a stronger partner does not compensate —
  exactly cadherin homophily).
- Compatibility `compat(i,j) = Σ_k relu(s_k)`; optional v2 folds heritable per-cell receptor
  weights into `adh` for ligand/receptor asymmetry without leaving the 32-bit budget.

#### B. Field-mediated bond formation (no pairwise pass)

Adhesion resolves through a **dedicated adhesion field** on the fine grid, reusing the existing
bilinear i32 scatter + resolve machinery:

1. Each cell scatters its adhesion phenotype into new fine-grid planes `ADH₀, ADH₁` (packed
   snorm16 pairs) — same footprint/bilinear deposit as density today.
2. A cell samples the *local* adhesion field (bicubic, same taps as morphology sensing). The local
   field encodes "what is nearby and what do they express" without any cell ever addressing
   another cell by slot id.
3. Bond propensity: `p_bind = σ(gain · compat̂ − bias)`, where `compat̂` is the compatibility
   between i's phenotype and the phenotype decoded from the local adhesion field. This is the
   field-mediated equivalent of receptor–ligand encounter: **cells bond where the chemistry
   matches.**
4. The deposit/sense loop is symmetric, so matched pairs reinforce each other's local field
   (positive feedback = real adhesive plaques), while mismatched neighbors contribute nothing —
   no superglue: incompatible phenotypes are simply invisible to each other.

Optional strengthening (selectin-style catch bonds): scale `p_bind` by local relative speed or
density gradient so bonds under mechanical load persist longer — one extra multiply, zero new passes.

#### C. RNN control (the decision stays with the RNN)

Extend the action readout (keep the O = 16 budget by re-allocating 1–2 outputs):

- **Adhesion drive** `y_adh ∈ [−1, 1]` (tanh): scales expression of all four protein channels
  around the heritable baseline: `expr[k] = clamp(baseline[k] + y_adh·gain, −1, 1)`.
  Negative drive = actively down-regulate adhesion (metastasis/dissemination analogue — real EMT
  switches cadherins off).
- **Conditional gate:** reuse one sensed morphogen (or a new dedicated "junction signal") as a
  Ca²⁺-like permissive condition: bonds may only *form* where `signal > threshold` (threshold
  heritable via one bit of `adh`). RNN + environment get joint control, mirroring calcium-
  dependent cadherin adhesion.
- The RNN cannot invent new specificities — it can only turn expression up/down and choose *when*
  to adhere. Specificity remains heritable.

#### D. Bond maintenance, decay, and mechanics

- **Maintenance cost:** each adhered neighbor costs a small ATP/tick (receptor turnover), budgeted
  from the existing emission-cost line. Cells that cannot pay spontaneously lose bonds —
  implemented by *not* scattering the adhesion phenotype while energy < upkeep, so the field
  feedback decays and `p_bind` falls below threshold. Bond decay is emergent, not a timer.
- **Mechanics:** adhered cells couple through the existing momentum/polarity field `(P_x, P_y)`:
  an adhered cell's polarity relaxes toward its adhesion-matched neighbors' momentum (adhesion is
  deposited into the momentum planes with phenotype weighting). This replaces "snap to partner"
  with the biological reality: adhesion couples cells through the mechanical medium, and the
  Particle-Lenia density preference already handles the rest (matched adhesion + matched preferred
  density = stable tissue).
- **Junction upgrade (gap-junction analogue):** cells whose adhesion exceeds a threshold may open
  a *channel*: a fraction of metabolic surplus transferred through the adhesion field between
  phenotype-matched neighbors (i32 scatter/resolve again). Efficiency < 1, so it is mutual aid,
  not free energy. This is the first genuine cooperation channel in the model and the substrate
  for the cheater dynamics in §2.5.

#### E. What this produces (expected emergent behavior)

- Phenotype-matched subpopulations sort into **clonal adhesive patches** (cadherin code → tissue
  boundary formation, Steinberg sorting-out) — without lineage bookkeeping in the bonding rule.
- **Tissue layers** where adhesion + density preference + shared momentum align; **enclosed
  regions** where high-adhesion belts close loops (tight-junction analogue).
- **Dissemination events** when a subpopulation down-regulates adhesion (EMT analogue) and
  disperses along morphogen gradients.
- Cheater/exploiter dynamics around junction sharing (§2.5) — the selective engine that turns
  aggregation into real collaboration.

#### F. Cost/benefit summary (why it stays honest)

| Added | Budget |
|---|---|
| `adh: u32` in cell record | +4 B/cell (repack affinity to snorm8 or widen traits to vec3<u32>) |
| Adhesion field planes | 2 fine-grid planes (rgba32float planes already exist; reuse packing) |
| New RNN outputs | 1–2 of the existing 16 |
| New passes | **zero** — deposit/sense rides `cell_uptake_demand` / `cell_sense_rnn` footprints |

---

## 2. Specialization

### 2.1 Biological baseline

The ~350 human cell types share one genome. Diversity is **differential expression**, governed by:

1. **Shared toolkit:** a conserved set of "toolkit" genes (TFs, receptors, structural proteins)
   whose *usage* differs per type. Toolkit mutations are usually lethal (pleiotropy);
   cis-regulatory (expression) mutations are the raw material of evolution.
2. **Gene regulatory networks (GRNs):** master regulators (MyoD, Pax5, GATA1) atop mutually
   repressive pairs → **bistable switches** that lock a cell into a commitment once the toggle
   flips past the separatrix.
3. **Epigenetic inheritance:** Polycomb/DNA-methylation marks are *self-templating* — copied at
   division with high fidelity and noise-resistant. This lets a differentiated state persist for
   hundreds of divisions and become canalized.
4. **Environment-biased fate:** Notch/Delta lateral inhibition, morphogen gradients, and mechanical
   cues bias toggle states *during development* — the same genome produces different outcomes in
   different microenvironments (plasticity with heritable anchors).
5. **Division of labor pays:** once types exist, aggregate membership rewards roles — interior
   cells get protection/nutrient sharing, surface cells get uptake access but exposure.
   Specialization is only evolutionarily stable because cooperation has fitness consequences.

### 2.2 From private genotypes to shared toolkit + heritable expression state

**Replace** the current per-cell private 416-byte int8 genome as the *primary* heritable unit with
a two-layer scheme:

- **Toolkit genome (world-level, shared):** a fixed pool of `K` "toolkit units" — small weight
  blocks / activation patterns (8–16 hidden-unit worth of contribution each) the RNN can recruit.
  The toolkit mutates only rarely (low λ, strongly constrained — pleiotropy analogue) and is
  shared by every cell. It is the *species'* genome.
- **Per-cell expression state `expr: u32`:** a bitmask/low-rank selector over toolkit units —
  which units this cell currently *expresses*. Copied at division with high fidelity
  (epigenome analogue), mutated slowly. Cell identity ≈ `expr` pattern, not raw weights.
- **Implementation in the existing layout:** `hidden: vec4<u32>` stays; add `expr: u32` next to
  `traits`. The hidden drive becomes
  `h' = tanh(W_in·x + W_rec·h + Σ_{k∈expr} toolkit_k(x))` — expression = which toolkit units are
  summed in. Reads stay cheap because `expr` selects from a small fixed table (K ≤ 32 → one
  gather / bit-packed selects).

This is the single biggest conceptual change: **cell type becomes a heritable, selectable object**
(a bit pattern) instead of an accident of random weight initialization.

### 2.3 Bistable commitment (the toggle mechanism)

- Reserve **2–4 hidden units as commitment toggles**: mutually repressive pairs with
  self-excitation (the leaky-tanh RNN is already bistable with self-weight > 1 — the spec notes
  this). Each stable configuration = one **commitment state**; 4 toggles → up to 16 canonical
  types (extendable by adding toggle pairs).
- **Commitment is written into `expr`:** when a toggle settles into state s, the corresponding
  toolkit units are added to (or removed from) `expr`. `expr` is the *persistent memory* of the
  commitment — the epigenetic layer.
- **Inheritance at division:** daughter inherits mother's `expr` with high fidelity
  (flip probability per bit ≈ `epigenetic_flip_prob`, default ~1–2%, itself heritable-tunable).
  The asymmetric epigenetic noise (`epigenetic_asym_sigma`) now applies to `expr` too — siblings
  in one division can commit differently, exactly like asymmetric stem-cell division.

### 2.4 Environment-biased switching (plasticity within a lifetime)

Toggle flip probabilities become **context-dependent**, sensed from fields the model already has:

| Cue (already simulated) | Fate bias (biological analogue) |
|---|---|
| Persistent high toxicity (η < 0 regions, corpse load) | favors "tolerant/detox" commitment (hepatocyte-like) |
| High local density `D_fine` | favors "adhesive/structural" commitment (cadherin-high, §1) |
| High nutrient gradient ∇E | favors "forager/motile" commitment (chemotactic type) |
| Low density / isolation | favors "stem/pluripotent" state (broad expr, can become anything) |
| Neighbor junction-signal level (§1.D morphogen) | lateral inhibition: high signal *suppresses* the same commitment in neighbors (Notch/Delta) — creates checkerboard patterning |

Mechanically this is a handful of extra terms in the toggle drive inside `cell_sense_rnn.wgsl`;
no new passes. Result: **one genome, many outcomes, plastic within a lifetime, anchored by
heritable `expr`.** Adaptation happens on the developmental timescale (fast); toolkit mutation
handles the evolutionary timescale (slow) — the same two-speed scheme real multicellularity uses.

### 2.5 Aggregate membership pays out in roles (making collaboration selectable)

With types existing, close the loop so specialization is *selected for*:

- **Position-in-aggregate sensing:** each cell senses its depth in the local aggregate via the
  density DoG signal `U` it already computes (interior ⇔ U high, surface ⇔ U near the preferred
  ring). Depth is the positional information that licenses role expression.
- **Role payouts (all through existing field channels, no admin flags):**
  - *Interior* cells: reduced basal cost (protected) but reduced direct uptake — they depend on
    the junction channel (§1.D) for nutrients.
  - *Surface* cells: uptake bonus (direct field access) but full exposure — they pay full basal +
    emission costs, and their loss breaks the aggregate.
  - *Junction providers* (cells expressing the channel phenotype): pay ATP/tick to run the shared
    channel; receive a small "coordination" benefit (reduced `expr` noise — more stable type).
    This is the first true public good in the model.
- **Cheater dynamics become possible and desirable:** a cell can express the adhesive surface
  phenotype (gaining membership + interior protection) while down-regulating junction
  contribution (free-riding). Selection then favors: policing (channel access gated by mutual
  adhesion strength — you must *also* adhere strongly to receive), apoptosis-like self-termination
  of damaged/free-roaming cheaters (a `birth_flag`-style self-kill output bit), and fair energy
  splits in the channel. **This is the engine that turns aggregation (§1) into genuine
  collaboration** — the same logic that makes eusociality, immune cooperation, and multicellular
  fairness evolve.

### 2.6 Terminal specialization (the extreme case, optional)

One toggle state disables division entirely (`birth_flag` forced 0 for that cell) but multiplies
uptake efficiency — the red-blood-cell analogue: somatic cells trade immortality for capacity and
are *replaced* by stem-state (`expr` ≈ empty/broad) daughters elsewhere. This single rule creates
the stem/soma distinction underlying most of the ~350 types and gives aggregates a renewable
workforce.

### 2.7 Expected outcomes & evaluation hooks

- **Cell-type diversity** becomes measurable: histogram of `expr` patterns per world; the
  evaluator's Tier-0/1 gates can score *type richness* alongside butterfly-likeness.
- **Tissue formation:** adhesive patches with internal differentiation (interior vs surface payout
  regions) — the "≥2 distinct color/state regions" gate in spec.md §7.2 finally has a generative
  mechanism instead of hoping RNN drift produces it.
- **Adaptation speed:** environment-biased switching lets a world respond to oasis shifts within
  hundreds of ticks (developmental) instead of waiting for genotype drift (evolutionary) —
  directly improving the open-ended discovery loop's hit rate.
- **Honesty preserved:** every mechanism is cost-bearing, field-mediated, and heritable; nothing
  is superglue. Bonds decay when unmaintained, types flip when the environment says so, and
  cooperation exists only where paying for it outcompetes free-riding.