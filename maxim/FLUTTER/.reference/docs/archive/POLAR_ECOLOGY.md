# Polar field ecology — experimental contract (v0.12)

## Why

The reference findings report general particle-field interactions and morphogen contours; the peer code in the supplied `yannik.zip` uses persistent polarity, bicubic analytical gradients, and a compact neural controller. Those motivate field-based mechanisms, not prescribed structural organization. We do not claim to know Fraser Price's original controller equations or copy the peer shader. v0.12 implements an independent local vector field and bilinear gradient observations. Explicit partner slots and springs are deferred; they would change the field-only contract.

## State and field semantics

16 fields, same storage layout: external energy (0), density (1), scalar signals (2–12), vector signal components (13–14) when enabled, reserve energy (15). With `polar_signals=0`, fields 13–14 retain ordinary scalar semantics and no polarity steering occurs. Network sizes and weights remain the same as v0.11; polarity adds two floats per cell. Newcomers receive a deterministic seeded random heading without changing the legacy position/genome RNG. Offspring inherit their parent's polarity; recurrent state still resets. At each surviving cell's settle phase, orientation blends toward its new velocity (default 15%) and renormalizes. A stationary cell retains its previous heading. No global axis is imposed except deterministic initial angles. The mode does not introduce independent angular motors.

Neural outputs 15 and 16 (zero-based) become orientation emission amplitude and signed response, respectively. Output 15 produces the integer components of `32 * amplitude * unit_polarity`, at a cost `ceil(norm(integer_vector)/8)`. Negative emissions reverse the direction; zero emits nothing. Contributions use existing order-independent CIC accumulation at the new cell position. Existing scalar outputs 4–14 remain available. Vector components diffuse locally with the signal diffusion divisor (at least 8 in multiscale mode) and decay toward zero with their own lifetime divisor. They do not use the long-range blur. Opposing contributions can cancel. Existing integer per-component clipping remains; very high concentrations can distort the angle. Deposits use the immutable previous-field/read/write phase contract; same-tick emissions do not feed the current settle calculation.

Let V be the bilinearly sampled vector (raw integer components divided by 512). Additional velocity increment is

    dv = 0.0025 * alignment_strength * a[16] * V / (1 + norm(V)).

Velocity components retain existing caps and movement cost. Positive response moves with the field, negative against it, and near-zero ignores it. Field strength is an upper bound on coupling, not a compulsory group alignment or neighbor search. The field includes each cell's earlier emissions, so self-following may occur; only experiments can show whether groups benefit. Local signaling cannot impose permanent neighbor retention, elasticity, permeability, membrane closure, or differentiation. No structural fitness is added. The existing density preference remains independent. All new logic is optional.

## Sensing and evolutionary comparison

Sensor frame 2 replaces the two off-center scalar samples with the X/Y derivatives of the bilinear normalized field at the local position. It retains 51 inputs, including the existing energy and velocity inputs. Each channel uses four scalar field reads rather than twelve. Derivatives are clipped to [-1,1]; they are exact within a bilinear texel, not globally smooth or bicubic. Frame 0 follows persistent polarity when enabled; frame 1 uses the previous Cartesian positions.

Expected mutation budget B gives probability B/P independently for each neural parameter P. Default B=0.8364 matches the old 16-neuron .0006 per-weight probability; 8/16/32/64 modes no longer automatically vary expected counts by width. A budget of -1 uses the legacy percentage; frozen inheritance and fresh-offspring modes retain their semantics. The four separate ecological genes retain their existing mutation policy. This is an expected count, not fixed-count mutation. A genuine network-width comparison should account for different initial genomes and equal environmental settings, not assert equal dynamics.

## Metrics

Study `--polar` compares the full template, no direct vector coupling, scalar signals with gradients, and scalar signals with Cartesian sample points. The first contrast isolates direct response while leaving emissions/sensors intact. Disabling the vector mode restores two scalar channels and the previous orientation semantics; it is a combined semantics ablation, not a single-force test. The final comparison also removes gradient sensing. Existing cavity and rim-identity metrics remain.

Headless samples include slot/birth identity, coordinates and velocity. Neighbor retention among survivors reports how many previously close pairs remain close given both cells survived. New `neighbor_pair_survival` tracks both members surviving, `neighbor_retention_all` tracks old pairs still close including deaths, and `local_velocity_alignment` is mean cosine of nonzero velocities of nearby pairs averaged across sampled frames. These are radius-based proxies, not bonds. Same sample interval and same seed/adapter are needed for comparisons. Uniform-null cavity controls measure static geometry, not ecological dependence on hotspots. Discovery is still a screening process; it does not use these new measurements as additional cell fitness.

## Rendering contract

Biological points scale visible core radius approximately with square root of normalized internal energy, with a small visibility floor and a bounded zoom response. Halo opacity is controlled by measured speed and user intensity; it has no physical significance. Equal-radius nearest-site geometry is drawn independently of core/halo; colored seam tint remains optional. No connection lines are drawn because no bonds exist. Raw points, old optics, pause/resume, continuous mode, Universe and counterfactual comparisons remain available.

## Performance and next work

State record 392 B; live format unchanged (FLV1 48 B), including authoritative position, energy, age and motion. Full analytical frames include polarity, not per-frame neural readback. The new orientation and field computations introduce modest extra arithmetic; gradient mode reduces nominal sensor fetch count, not necessarily overall bandwidth or frame time. The existing seam/halo rendering adds optional instances. Use raw points or turn halo off for minimal rendering overhead. The existing benchmark remains useful for comparison at identical settings and widths. Native testing remains required.

Next gates: validate on RTX 4070 SUPER, compare matched arms and investigate promising sustained groups; real GPU profiling, packed weights/sharded buffers, persistent checkpoints and true multiresolution fields. If local signal-based coherence remains transient across searches, consider slow structural material or optional reciprocal adhesion in a separately labeled extension. Do not add a hardcoded membrane constructor or reward circle formation inside the simulation.
