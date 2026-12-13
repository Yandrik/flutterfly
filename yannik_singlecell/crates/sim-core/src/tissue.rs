//! Tissue metrics of a checkpoint: which cells hold on to each other, how big the bodies they form
//! are, what adhesion types live in each body and where, and, given a second checkpoint of the same
//! run, how cells and bodies moved and whether bodies persisted, split or merged.
//!
//! ```sh
//! sim-server tissue-metrics world.flf [later.flf] [--summary] \
//! cargo run --release -p sim-core --example tissue_metrics -- world.flf [later.flf] \
//!     [--out metrics.json] [--png prefix] [--png-size 2048] [--crop cx,cy,size] \
//!     [--thresholds contact,0,0.25,0.5] [--png-threshold 0.25] [--body-range 20,2000]
//! ```
//!
//! Runs on the CPU only (no GPU needed) and writes JSON to `--out` or stdout.
//!
//! Definitions (distances in cell diameters, `s = |p_j - p_i| / cell_diameter_texels` on the torus):
//!
//! - **Contact**: two live cells with `s < reach`, `reach = clamp(adhesion_range, 1.1, 2.0)` as in
//!   contact.wgsl.
//! - **Affinity** of a contact: `clamp(adhesion_base + dot(a_i.xyz, a_j.xyz), -1, 1)` (with
//!   `adhesion_complement`, the product of the third values counts negative), the pair
//!   rule of contact.wgsl without the polarity shaping.
//! - **Bond** at threshold `θ`: a contact with affinity `> θ`. The threshold `contact` bonds every
//!   contact (affinity ignored), which is the only meaningful choice while adhesion is off.
//! - **Body**: a connected component of bonds. Bodies of `body-range` size are **organisms**.
//! - **Adhesion type** of a cell: each of its three adhesion values quantised to -, 0, + at ±1/3,
//!   27 types. A body's **effective types** is `exp` of the Shannon entropy of its type shares.
//! - **Compartments**: how strongly the adhesion values of cells in contact inside one body
//!   correlate, `Σ (a_i - m)·(a_j - m) / (contacts · mean |a - m|²)` over the body's internal
//!   contacts (Moran's I of the adhesion vector): about 0 when the types are mixed, towards 1 when
//!   each type holds its own region. `type_assortativity` is the same idea on the quantised types:
//!   `(f_same - Σp²) / (1 - Σp²)`. Both are null for bodies of one type.
//! - **Surface** cell: fewer than three neighbours in its own body, or a gap of more than 130° in
//!   the directions to them.
//! - **Squeeze**: `Σ max(1 - s, 0)` over contacts (as contact.wgsl). **Tension**: the pull of the
//!   stretched positive bonds, `Σ strength · affinity · min((s - 1) / 0.2, 1) · (1 - smoothstep(0.75,
//!   1, t))`, in the units of the motor force.

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use crate::checkpoint::{CheckpointMeta, read_checkpoint_state};
use crate::config::SimConfig;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

const SURFACE_GAP: f32 = 130.0 / 360.0 * TAU;
const BOND_RAMP: f32 = 0.2;
/// Bodies listed one by one in the JSON, largest first.
const LISTED_BODIES: usize = 60;

// ------------------------------------------------------------------------------------------------
// World
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Live {
    id: u32,
    pos: [f32; 2],
    speed: f32,
    energy: f32,
    age: f32,
    a: [f32; 4],
}

#[derive(Clone, Copy)]
struct Contact {
    j: u32,
    /// Unit direction from this cell to the other (texel space, wrapped).
    dir: [f32; 2],
    affinity: f32,
}

struct World {
    path: PathBuf,
    config: SimConfig,
    preset: String,
    seed: u64,
    tick: u32,
    grid: f32,
    dc: f32,
    reach: f32,
    cells: Vec<Live>,
    /// CSR adjacency of contacts.
    offsets: Vec<usize>,
    contacts: Vec<Contact>,
    squeeze: Vec<f32>,
    tension: Vec<f32>,
}

fn wrap(d: f32, size: f32) -> f32 {
    d - size * (d / size).round()
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn type_of(a: [f32; 4]) -> usize {
    let q = |v: f32| {
        if v < -1.0 / 3.0 {
            0
        } else if v > 1.0 / 3.0 {
            2
        } else {
            1
        }
    };
    q(a[0]) * 9 + q(a[1]) * 3 + q(a[2])
}

impl World {
    fn load(path: &Path) -> Result<Self> {
        let (meta, state) = read_checkpoint_state(path)?;
        let dc = meta.config.cell_diameter_texels;
        let mut cells = Vec::new();
        for (slot, c) in state.cells.iter().enumerate() {
            if c.flags_color >> 24 & 1 != 1 {
                continue;
            }
            let a = state.adhesion[slot]
                .to_le_bytes()
                .map(|b| (b as i8 as f32 / 127.0).max(-1.0));
            cells.push(Live {
                id: state.cell_ids[slot],
                pos: c.pos,
                speed: (c.vel[0] * c.vel[0] + c.vel[1] * c.vel[1]).sqrt() / dc,
                energy: c.energy,
                age: c.age,
                a,
            });
        }
        let CheckpointMeta {
            config,
            preset_name,
            seed,
            tick,
            ..
        } = meta;
        Ok(Self::new(path, config, preset_name, seed, tick, cells))
    }

    fn new(
        path: &Path,
        config: SimConfig,
        preset: String,
        seed: u64,
        tick: u32,
        cells: Vec<Live>,
    ) -> Self {
        let cfg = &config;
        let grid = cfg.grid_size as f32;
        let dc = cfg.cell_diameter_texels;
        let reach = cfg.adhesion_range.clamp(1.1, 2.0);

        // Buckets at least one reach wide.
        let cutoff = reach * dc;
        let side = ((grid / cutoff).floor() as usize).max(1);
        let bucket_of = |p: [f32; 2]| -> (usize, usize) {
            let f = |v: f32| ((v.rem_euclid(grid) / grid * side as f32) as usize).min(side - 1);
            (f(p[0]), f(p[1]))
        };
        let mut buckets = vec![Vec::<u32>::new(); side * side];
        for (i, c) in cells.iter().enumerate() {
            let (x, y) = bucket_of(c.pos);
            buckets[y * side + x].push(i as u32);
        }
        let mut offs: Vec<usize> = [side - 1, 0, 1].iter().map(|o| o % side).collect();
        offs.sort_unstable();
        offs.dedup();

        let base = cfg.adhesion_base;
        let strength = cfg.adhesion_strength;
        // With `adhesion_complement`, the third value sticks to its opposite.
        let third = if cfg.adhesion_complement { -1.0 } else { 1.0 };
        let mut offsets = Vec::with_capacity(cells.len() + 1);
        let mut contacts = Vec::new();
        let mut squeeze = vec![0.0; cells.len()];
        let mut tension = vec![0.0; cells.len()];
        offsets.push(0);
        for (i, me) in cells.iter().enumerate() {
            let (bx, by) = bucket_of(me.pos);
            for &oy in &offs {
                for &ox in &offs {
                    for &j in &buckets[(by + oy) % side * side + (bx + ox) % side] {
                        if j as usize == i {
                            continue;
                        }
                        let other = &cells[j as usize];
                        let d = [
                            wrap(other.pos[0] - me.pos[0], grid),
                            wrap(other.pos[1] - me.pos[1], grid),
                        ];
                        let r = (d[0] * d[0] + d[1] * d[1]).sqrt();
                        if r >= cutoff {
                            continue;
                        }
                        let s = r / dc;
                        let dir = if r > 1e-6 {
                            [d[0] / r, d[1] / r]
                        } else {
                            [1.0, 0.0]
                        };
                        let affinity = (base
                            + me.a[0] * other.a[0]
                            + me.a[1] * other.a[1]
                            + third * me.a[2] * other.a[2])
                            .clamp(-1.0, 1.0);
                        squeeze[i] += (1.0 - s).max(0.0);
                        if affinity > 0.0 && s >= 1.0 {
                            let t = ((s - 1.0) / (reach - 1.0)).clamp(0.0, 1.0);
                            tension[i] += strength
                                * affinity
                                * ((s - 1.0) / BOND_RAMP).min(1.0)
                                * (1.0 - smoothstep(0.75, 1.0, t));
                        }
                        contacts.push(Contact { j, dir, affinity });
                    }
                }
            }
            offsets.push(contacts.len());
        }
        Self {
            path: path.to_path_buf(),
            config,
            preset,
            seed,
            tick,
            grid,
            dc,
            reach,
            cells,
            offsets,
            contacts,
            squeeze,
            tension,
        }
    }

    fn contacts_of(&self, i: usize) -> &[Contact] {
        &self.contacts[self.offsets[i]..self.offsets[i + 1]]
    }

    fn bonded(threshold: Option<f32>, c: &Contact) -> bool {
        threshold.is_none_or(|t| c.affinity > t)
    }

    /// Body index of every cell, and body sizes; bodies are numbered largest first.
    fn bodies(&self, threshold: Option<f32>) -> (Vec<u32>, Vec<usize>) {
        let n = self.cells.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                parent[x as usize] = parent[parent[x as usize] as usize];
                x = parent[x as usize];
            }
            x
        }
        for i in 0..n {
            for c in self.contacts_of(i) {
                if (c.j as usize) > i && Self::bonded(threshold, c) {
                    let (a, b) = (find(&mut parent, i as u32), find(&mut parent, c.j));
                    if a != b {
                        parent[a.max(b) as usize] = a.min(b);
                    }
                }
            }
        }
        let roots: Vec<u32> = (0..n as u32).map(|i| find(&mut parent, i)).collect();
        let mut size_of_root: HashMap<u32, usize> = HashMap::new();
        for &r in &roots {
            *size_of_root.entry(r).or_default() += 1;
        }
        let mut order: Vec<(u32, usize)> = size_of_root.into_iter().collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let index: HashMap<u32, u32> = order
            .iter()
            .enumerate()
            .map(|(k, &(r, _))| (r, k as u32))
            .collect();
        (
            roots.iter().map(|r| index[r]).collect(),
            order.iter().map(|&(_, s)| s).collect(),
        )
    }
}

// ------------------------------------------------------------------------------------------------
// One threshold
// ------------------------------------------------------------------------------------------------

struct Options {
    thresholds: Vec<Option<f32>>,
    png_threshold: Option<f32>,
    min_body: usize,
    max_body: usize,
    png: Option<String>,
    png_size: u32,
    crop: Option<[f32; 3]>,
}

fn threshold_label(t: Option<f32>) -> String {
    t.map_or("contact".to_string(), |t| format!("{t}"))
}

#[derive(Default, Clone)]
struct BodyStats {
    n: usize,
    centre: [f32; 2],
    wraps: bool,
    rg: f32,
    aspect: f32,
    eff_types: f32,
    mean_a: [f32; 4],
    spread: f32,
    moran: Option<f32>,
    assort: Option<f32>,
    surface_share: f32,
    surface_shift: Option<f32>,
    d_energy: Option<f32>,
    d_age: Option<f32>,
    d_squeeze: Option<f32>,
    d_tension: Option<f32>,
}

fn entropy_exp(counts: &[usize]) -> f32 {
    let total: usize = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let h: f64 = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / total as f64;
            -p * p.ln()
        })
        .sum();
    h.exp() as f32
}

fn mean_of(xs: impl Iterator<Item = f32>) -> Option<f32> {
    let (mut s, mut n) = (0.0f64, 0usize);
    for x in xs {
        s += x as f64;
        n += 1;
    }
    (n > 0).then(|| (s / n as f64) as f32)
}

/// Per-cell surface flag for the given body labels.
fn surface_flags(w: &World, labels: &[u32]) -> Vec<bool> {
    let mut angles = Vec::new();
    (0..w.cells.len())
        .map(|i| {
            angles.clear();
            for c in w.contacts_of(i) {
                if labels[c.j as usize] == labels[i] {
                    angles.push(c.dir[1].atan2(c.dir[0]));
                }
            }
            if angles.len() < 3 {
                return true;
            }
            angles.sort_by(f32::total_cmp);
            let mut gap = angles[0] + TAU - angles[angles.len() - 1];
            for k in 1..angles.len() {
                gap = gap.max(angles[k] - angles[k - 1]);
            }
            gap > SURFACE_GAP
        })
        .collect()
}

fn body_stats(
    w: &World,
    threshold: Option<f32>,
    labels: &[u32],
    surface: &[bool],
    members: &[u32],
) -> BodyStats {
    let n = members.len();
    let body = labels[members[0] as usize];
    // Unwrap positions along bonds, breadth first.
    let mut unwrapped: HashMap<u32, [f32; 2]> = HashMap::with_capacity(n);
    let start = members[0];
    unwrapped.insert(start, w.cells[start as usize].pos);
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some(i) = queue.pop_front() {
        let p = unwrapped[&i];
        for c in w.contacts_of(i as usize) {
            if labels[c.j as usize] == body
                && World::bonded(threshold, c)
                && !unwrapped.contains_key(&c.j)
            {
                let q = w.cells[c.j as usize].pos;
                let d = [wrap(q[0] - p[0], w.grid), wrap(q[1] - p[1], w.grid)];
                unwrapped.insert(c.j, [p[0] + d[0], p[1] + d[1]]);
                queue.push_back(c.j);
            }
        }
    }
    let pts: Vec<[f32; 2]> = members.iter().map(|m| unwrapped[m]).collect();
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    let mut m = [0.0f64; 2];
    for p in &pts {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
            m[k] += p[k] as f64 / n as f64;
        }
    }
    let wraps = (0..2).any(|k| hi[k] - lo[k] > 0.5 * w.grid);
    let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
    for p in &pts {
        let (dx, dy) = (p[0] as f64 - m[0], p[1] as f64 - m[1]);
        sxx += dx * dx / n as f64;
        syy += dy * dy / n as f64;
        sxy += dx * dy / n as f64;
    }
    let tr = sxx + syy;
    let det = sxx * syy - sxy * sxy;
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(1e-12));
    let rg = (tr.sqrt() / w.dc as f64) as f32;
    let aspect = (l1 / l2).sqrt() as f32;

    let mut counts = [0usize; 27];
    let mut mean_a = [0.0f32; 4];
    for &i in members {
        let c = &w.cells[i as usize];
        counts[type_of(c.a)] += 1;
        for k in 0..4 {
            mean_a[k] += c.a[k] / n as f32;
        }
    }
    let var: f32 = members
        .iter()
        .map(|&i| {
            let a = w.cells[i as usize].a;
            (0..3).map(|k| (a[k] - mean_a[k]).powi(2)).sum::<f32>()
        })
        .sum::<f32>()
        / n as f32;
    let sum_p2: f32 = counts.iter().map(|&c| (c as f32 / n as f32).powi(2)).sum();
    let (mut cov, mut same, mut pairs) = (0.0f64, 0usize, 0usize);
    for &i in members {
        let a = w.cells[i as usize].a;
        for c in w.contacts_of(i as usize) {
            if labels[c.j as usize] != body {
                continue;
            }
            let b = w.cells[c.j as usize].a;
            cov += (0..3)
                .map(|k| ((a[k] - mean_a[k]) * (b[k] - mean_a[k])) as f64)
                .sum::<f64>();
            same += usize::from(type_of(a) == type_of(b));
            pairs += 1;
        }
    }
    let moran = (var > 1e-3 && pairs > 0).then(|| (cov / (pairs as f64 * var as f64)) as f32);
    let assort = (1.0 - sum_p2 > 0.05 && pairs > 0)
        .then(|| (same as f32 / pairs as f32 - sum_p2) / (1.0 - sum_p2));

    let (surf, inner): (Vec<u32>, Vec<u32>) = members.iter().partition(|&&i| surface[i as usize]);
    let both = !surf.is_empty() && !inner.is_empty();
    let diff = |f: &dyn Fn(u32) -> f32| -> Option<f32> {
        both.then(|| {
            mean_of(surf.iter().map(|&i| f(i))).unwrap()
                - mean_of(inner.iter().map(|&i| f(i))).unwrap()
        })
    };
    let surface_shift = both.then(|| {
        let mean3 = |set: &[u32]| -> [f32; 3] {
            let mut m = [0.0; 3];
            for &i in set {
                for k in 0..3 {
                    m[k] += w.cells[i as usize].a[k] / set.len() as f32;
                }
            }
            m
        };
        let (s, i) = (mean3(&surf), mean3(&inner));
        (0..3).map(|k| (s[k] - i[k]).powi(2)).sum::<f32>().sqrt()
    });

    BodyStats {
        n,
        centre: [
            m[0].rem_euclid(w.grid as f64) as f32,
            m[1].rem_euclid(w.grid as f64) as f32,
        ],
        wraps,
        rg,
        aspect,
        eff_types: entropy_exp(&counts),
        mean_a,
        spread: var.sqrt(),
        moran,
        assort,
        surface_share: surf.len() as f32 / n as f32,
        surface_shift,
        d_energy: diff(&|i| w.cells[i as usize].energy),
        d_age: diff(&|i| w.cells[i as usize].age),
        d_squeeze: diff(&|i| w.squeeze[i as usize]),
        d_tension: diff(&|i| w.tension[i as usize]),
    }
}

fn r3(x: f32) -> Value {
    if x.is_finite() {
        json!((x as f64 * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}

fn ro(x: Option<f32>) -> Value {
    x.map_or(Value::Null, r3)
}

/// Cell-weighted mean of a per-body value over the bodies where it is defined.
fn weighted(bodies: &[BodyStats], f: impl Fn(&BodyStats) -> Option<f32>) -> Option<f32> {
    let (mut s, mut n) = (0.0f64, 0usize);
    for b in bodies {
        if let Some(v) = f(b) {
            s += v as f64 * b.n as f64;
            n += b.n;
        }
    }
    (n > 0).then(|| (s / n as f64) as f32)
}

/// Cell-weighted summaries over a group of bodies; shares are of all live cells.
fn group_json(bodies: &[BodyStats], live: usize) -> Value {
    let share = |pred: &dyn Fn(&BodyStats) -> bool| -> Value {
        r3(bodies
            .iter()
            .filter(|b| pred(b))
            .map(|b| b.n)
            .sum::<usize>() as f32
            / live as f32)
    };
    json!({
        "bodies": bodies.len(),
        "eff_types": ro(weighted(bodies, |b| Some(b.eff_types))),
        "adhesion_spread": ro(weighted(bodies, |b| Some(b.spread))),
        "multi_type_share": share(&|b| b.eff_types >= 1.5),
        "compartmented_share": share(&|b| b.eff_types >= 1.5 && b.moran.unwrap_or(0.0) >= 0.3),
        "compartments_moran": ro(weighted(bodies, |b| b.moran)),
        "type_assortativity": ro(weighted(bodies, |b| b.assort)),
        "rg_dc": ro(weighted(bodies, |b| Some(b.rg))),
        "aspect": ro(weighted(bodies, |b| Some(b.aspect))),
        "surface_share": ro(weighted(bodies, |b| Some(b.surface_share))),
        "surface_type_shift": ro(weighted(bodies, |b| b.surface_shift)),
        "surface_minus_interior": {
            "energy": ro(weighted(bodies, |b| b.d_energy)),
            "age": ro(weighted(bodies, |b| b.d_age)),
            "squeeze": ro(weighted(bodies, |b| b.d_squeeze)),
            "tension": ro(weighted(bodies, |b| b.d_tension)),
        },
    })
}

struct Analysis {
    labels: Vec<u32>,
    sizes: Vec<usize>,
    stats: Vec<Option<BodyStats>>,
    json: Value,
}

fn analyse(w: &World, threshold: Option<f32>, opt: &Options) -> Analysis {
    let (labels, sizes) = w.bodies(threshold);
    let n = w.cells.len().max(1);
    let surface = surface_flags(w, &labels);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); sizes.len()];
    for (i, &l) in labels.iter().enumerate() {
        members[l as usize].push(i as u32);
    }
    let mut stats: Vec<Option<BodyStats>> = vec![None; sizes.len()];
    for (b, m) in members.iter().enumerate() {
        if m.len() >= opt.min_body {
            stats[b] = Some(body_stats(w, threshold, &labels, &surface, m));
        }
    }

    let share = |pred: &dyn Fn(usize) -> bool| -> f32 {
        sizes.iter().filter(|&&s| pred(s)).sum::<usize>() as f32 / n as f32
    };
    let mut hist = Vec::new();
    let mut lo = 1usize;
    while lo <= sizes.first().copied().unwrap_or(1) {
        let hi = lo * 2 - 1;
        hist.push(json!({"min": lo, "max": hi, "bodies": sizes.iter().filter(|&&s| s >= lo && s <= hi).count(),
            "cell_share": r3(share(&|s| s >= lo && s <= hi))}));
        lo *= 2;
    }
    // Cell-weighted median body size: the size of the body the median cell is in.
    let mut acc = 0usize;
    let median = sizes.iter().rev().find(|&&s| {
        acc += s;
        acc * 2 >= n
    });
    let organisms: Vec<BodyStats> = stats
        .iter()
        .flatten()
        .filter(|b| b.n <= opt.max_body && !b.wraps)
        .cloned()
        .collect();
    let discrete: Vec<BodyStats> = stats
        .iter()
        .flatten()
        .filter(|b| !b.wraps)
        .cloned()
        .collect();
    let organism_cells: usize = organisms.iter().map(|b| b.n).sum();
    let discrete_cells: usize = discrete.iter().map(|b| b.n).sum();
    let wrapping_cells: usize = stats
        .iter()
        .flatten()
        .filter(|b| b.wraps)
        .map(|b| b.n)
        .sum();
    let bonds = w
        .contacts
        .iter()
        .filter(|c| World::bonded(threshold, c))
        .count();
    let listed: Vec<Value> = stats
        .iter()
        .flatten()
        .take(LISTED_BODIES)
        .map(|b| {
            json!({
                "n": b.n, "centre": [r3(b.centre[0]), r3(b.centre[1])], "wraps": b.wraps,
                "rg_dc": r3(b.rg), "aspect": r3(b.aspect), "eff_types": r3(b.eff_types),
                "mean_adhesion": b.mean_a.map(r3), "adhesion_spread": r3(b.spread),
                "compartments_moran": ro(b.moran), "type_assortativity": ro(b.assort),
                "surface_share": r3(b.surface_share), "surface_type_shift": ro(b.surface_shift),
                "surface_minus_interior": {"energy": ro(b.d_energy), "age": ro(b.d_age),
                    "squeeze": ro(b.d_squeeze), "tension": ro(b.d_tension)},
            })
        })
        .collect();
    let json = json!({
        "threshold": threshold_label(threshold),
        "bond_share_of_contacts": r3(bonds as f32 / w.contacts.len().max(1) as f32),
        "bodies": sizes.len(),
        "loner_share": r3(share(&|s| s == 1)),
        "small_share": r3(share(&|s| s > 1 && s < opt.min_body)),
        "organism_share": r3(organism_cells as f32 / n as f32),
        "oversize_share": r3(share(&|s| s > opt.max_body)),
        "largest_share": r3(sizes.first().copied().unwrap_or(0) as f32 / n as f32),
        "largest_wraps": stats.first().cloned().flatten().is_some_and(|b| b.wraps),
        "median_body_of_a_cell": median.copied().unwrap_or(0),
        "size_histogram": hist,
        "discrete_share": r3(discrete_cells as f32 / n as f32),
        "wrapping_share": r3(wrapping_cells as f32 / n as f32),
        "organisms": group_json(&organisms, n),
        "discrete_bodies": group_json(&discrete, n),
        "largest_bodies": listed,
    });
    Analysis {
        labels,
        sizes,
        stats,
        json,
    }
}

fn world_json(w: &World) -> Value {
    let n = w.cells.len().max(1) as f32;
    let mut counts = [0usize; 27];
    let (mut len, mut speed) = (0.0f32, 0.0f32);
    for c in &w.cells {
        counts[type_of(c.a)] += 1;
        len += (c.a[0] * c.a[0] + c.a[1] * c.a[1] + c.a[2] * c.a[2]).sqrt() / n;
        speed += c.speed / n;
    }
    let mut aff_hist = [0usize; 8];
    for c in &w.contacts {
        aff_hist[(((c.affinity + 1.0) / 0.25) as usize).min(7)] += 1;
    }
    let pairs = w.contacts.len().max(1) as f32;
    let cfg = &w.config;
    json!({
        "path": w.path.display().to_string(),
        "preset": w.preset,
        "tick": w.tick,
        "live": w.cells.len(),
        "adhesion_on": cfg.adhesion,
        "grid_size": cfg.grid_size,
        "cell_diameter_texels": w.dc,
        "reach_dc": w.reach,
        "adhesion_base": cfg.adhesion_base,
        "contacts_per_cell": r3(w.contacts.len() as f32 / n),
        "mean_adhesion_length": r3(len),
        "eff_types": r3(entropy_exp(&counts)),
        "mean_speed_dc_per_tick": r3(speed),
        "mean_squeeze": r3(w.squeeze.iter().sum::<f32>() / n),
        "mean_tension": r3(w.tension.iter().sum::<f32>() / n),
        "affinity_histogram_-1..1_step_0.25": aff_hist.map(|c| r3(c as f32 / pairs)),
    })
}

// ------------------------------------------------------------------------------------------------
// Two checkpoints
// ------------------------------------------------------------------------------------------------

fn percentile(sorted: &[f32], q: f32) -> Option<f32> {
    (!sorted.is_empty()).then(|| sorted[((sorted.len() - 1) as f32 * q).round() as usize])
}

fn motion_json(a: &World, b: &World, opt: &Options, aa: &[Analysis], ba: &[Analysis]) -> Value {
    let ticks = b.tick as f32 - a.tick as f32;
    let mut count: HashMap<u32, (u32, usize)> = HashMap::new();
    for (i, c) in b.cells.iter().enumerate() {
        count
            .entry(c.id)
            .and_modify(|e| e.1 += 1)
            .or_insert((i as u32, 1));
    }
    let mut seen_a: HashMap<u32, usize> = HashMap::new();
    for c in &a.cells {
        *seen_a.entry(c.id).or_default() += 1;
    }
    // (index in a, index in b, displacement in texels)
    let mut pairs: Vec<(usize, usize, [f32; 2])> = Vec::new();
    for (i, c) in a.cells.iter().enumerate() {
        if seen_a[&c.id] != 1 {
            continue;
        }
        if let Some(&(j, 1)) = count.get(&c.id) {
            let q = b.cells[j as usize].pos;
            pairs.push((
                i,
                j as usize,
                [wrap(q[0] - c.pos[0], a.grid), wrap(q[1] - c.pos[1], a.grid)],
            ));
        }
    }
    let mut dist: Vec<f32> = pairs
        .iter()
        .map(|p| (p.2[0].hypot(p.2[1])) / a.dc)
        .collect();
    dist.sort_by(f32::total_cmp);

    let mut per_threshold = Vec::new();
    for (k, &threshold) in opt.thresholds.iter().enumerate() {
        let (la, lb) = (&aa[k], &ba[k]);
        // Where the survivors of every body of `a` went, and where those of `b` came from.
        let mut to: HashMap<u32, HashMap<u32, usize>> = HashMap::new();
        let mut from: HashMap<u32, HashMap<u32, usize>> = HashMap::new();
        let mut disp: HashMap<u32, Vec<[f32; 2]>> = HashMap::new();
        for &(i, j, d) in &pairs {
            let (x, y) = (la.labels[i], lb.labels[j]);
            *to.entry(x).or_default().entry(y).or_default() += 1;
            *from.entry(y).or_default().entry(x).or_default() += 1;
            disp.entry(x).or_default().push(d);
        }
        let is_org = |sizes: &[usize], b: u32| sizes[b as usize] >= opt.min_body;
        let mut outcome: HashMap<&str, (usize, usize)> = HashMap::new();
        let mut centre_moves = Vec::new();
        let mut flows = Vec::new();
        let mut drifts = Vec::new();
        for (x, size) in la.sizes.iter().enumerate() {
            // Every discrete body (at least `min_body` cells, not wrapping the torus).
            if la.stats[x].as_ref().is_none_or(|b| b.wraps) {
                continue;
            }
            let x = x as u32;
            let dest = to.get(&x).cloned().unwrap_or_default();
            let survivors: usize = dest.values().sum();
            let kind = if survivors * 4 < *size || survivors < 3 {
                "lost"
            } else {
                let big: Vec<(u32, usize)> = dest
                    .iter()
                    .filter(|&(&y, &c)| is_org(&lb.sizes, y) && c * 5 >= survivors)
                    .map(|(&y, &c)| (y, c))
                    .collect();
                let in_small: usize = dest
                    .iter()
                    .filter(|&(&y, _)| !is_org(&lb.sizes, y))
                    .map(|(_, &c)| c)
                    .sum();
                if big.len() >= 2 {
                    "split"
                } else if big.is_empty() || in_small * 2 > survivors {
                    "dissolved"
                } else {
                    let y = big[0].0;
                    let src = &from[&y];
                    let src_total: usize = src.values().sum();
                    let sources = src
                        .iter()
                        .filter(|&(&s, &c)| is_org(&la.sizes, s) && c * 5 >= src_total)
                        .count();
                    // Absorbed into a body that mostly came from elsewhere counts as a merger too.
                    let own = src.get(&x).copied().unwrap_or(0);
                    if sources >= 2 || own * 2 < src_total {
                        "merged"
                    } else {
                        if let (Some(sa), Some(sb)) =
                            (la.stats[x as usize].as_ref(), lb.stats[y as usize].as_ref())
                            && !sa.wraps
                            && !sb.wraps
                        {
                            let d = [
                                wrap(sb.centre[0] - sa.centre[0], a.grid),
                                wrap(sb.centre[1] - sa.centre[1], a.grid),
                            ];
                            centre_moves.push(d[0].hypot(d[1]) / a.dc);
                            let ds = &disp[&x];
                            let m = [
                                ds.iter().map(|d| d[0]).sum::<f32>() / ds.len() as f32,
                                ds.iter().map(|d| d[1]).sum::<f32>() / ds.len() as f32,
                            ];
                            drifts.push(m[0].hypot(m[1]) / a.dc);
                            flows.push(
                                ds.iter()
                                    .map(|d| (d[0] - m[0]).hypot(d[1] - m[1]))
                                    .sum::<f32>()
                                    / ds.len() as f32
                                    / a.dc,
                            );
                        }
                        "persisted"
                    }
                }
            };
            let e = outcome.entry(kind).or_default();
            e.0 += 1;
            e.1 += *size;
        }
        let total_cells: usize = outcome.values().map(|v| v.1).sum();
        centre_moves.sort_by(f32::total_cmp);
        flows.sort_by(f32::total_cmp);
        drifts.sort_by(f32::total_cmp);
        let kinds: serde_json::Map<String, Value> = ["persisted", "split", "merged", "dissolved", "lost"]
            .iter()
            .map(|&k| {
                let (bodies, cells) = outcome.get(k).copied().unwrap_or_default();
                (k.to_string(), json!({"bodies": bodies, "cell_share": r3(cells as f32 / total_cells.max(1) as f32)}))
            })
            .collect();
        per_threshold.push(json!({
            "threshold": threshold_label(threshold),
            "discrete_body_fate": kinds,
            "centre_move_dc_median": ro(percentile(&centre_moves, 0.5)),
            "centre_move_dc_p90": ro(percentile(&centre_moves, 0.9)),
            "survivor_drift_dc_median": ro(percentile(&drifts, 0.5)),
            "internal_flow_dc_median": ro(percentile(&flows, 0.5)),
        }));
    }
    json!({
        "ticks_between": ticks,
        "survivors": pairs.len(),
        "survivor_share_of_first": r3(pairs.len() as f32 / a.cells.len().max(1) as f32),
        "cell_move_dc": {"median": ro(percentile(&dist, 0.5)), "p90": ro(percentile(&dist, 0.9)),
            "mean": ro(mean_of(dist.iter().copied()))},
        "bodies": per_threshold,
    })
}

// ------------------------------------------------------------------------------------------------
// Pictures
// ------------------------------------------------------------------------------------------------

fn hash_colour(k: u32) -> [f32; 3] {
    let mut x = k.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    let h = (x & 0xFFFF) as f32 / 65536.0;
    let v = 0.75 + 0.25 * ((x >> 16) & 0xFF) as f32 / 255.0;
    crate::layout::hsv_to_rgb(h, 0.8, v)
}

fn write_png(path: &str, size: u32, rgb: &[u8]) -> Result<()> {
    let file = BufWriter::new(File::create(path).with_context(|| format!("cannot write {path}"))?);
    let mut enc = png::Encoder::new(file, size, size);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgb)?;
    eprintln!("wrote {path}");
    Ok(())
}

/// Discs of one cell diameter, coloured by `colour`, over the world or a square crop.
fn draw(w: &World, opt: &Options, colour: &dyn Fn(usize) -> [f32; 3]) -> Vec<u8> {
    let size = opt.png_size as usize;
    let (cx, cy, view) = match opt.crop {
        Some([x, y, s]) => (x, y, s),
        None => (w.grid / 2.0, w.grid / 2.0, w.grid),
    };
    let scale = size as f32 / view;
    let radius = (0.5 * w.dc * scale).max(0.7);
    let mut img = vec![0u8; size * size * 3];
    for k in 0..size * size {
        img[k * 3..k * 3 + 3].copy_from_slice(&[6, 8, 12]);
    }
    let full = opt.crop.is_none();
    for (i, c) in w.cells.iter().enumerate() {
        let px = (wrap(c.pos[0] - cx, w.grid) + view / 2.0) * scale;
        let py = (wrap(c.pos[1] - cy, w.grid) + view / 2.0) * scale;
        if !full
            && (px < -radius
                || py < -radius
                || px > size as f32 + radius
                || py > size as f32 + radius)
        {
            continue;
        }
        let rgb = colour(i).map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8);
        let r = radius.ceil() as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let (x, y) = ((px + dx as f32).floor(), (py + dy as f32).floor());
                if (x + 0.5 - px).powi(2) + (y + 0.5 - py).powi(2) > radius * radius {
                    continue;
                }
                let (mut x, mut y) = (x as i64, y as i64);
                if full {
                    x = x.rem_euclid(size as i64);
                    y = y.rem_euclid(size as i64);
                } else if x < 0 || y < 0 || x >= size as i64 || y >= size as i64 {
                    continue;
                }
                let o = (y as usize * size + x as usize) * 3;
                img[o..o + 3].copy_from_slice(&rgb);
            }
        }
    }
    img
}

fn pictures(w: &World, opt: &Options, analysis: &Analysis, prefix: &str) -> Result<()> {
    let srgb_to_linear = |v: f32| v.powf(2.2);
    let bodies = |i: usize| -> [f32; 3] {
        let b = analysis.labels[i];
        let s = analysis.sizes[b as usize];
        if s == 1 {
            [0.10, 0.03, 0.03]
        } else if s < opt.min_body {
            [0.06, 0.06, 0.07]
        } else if s > opt.max_body {
            [0.55, 0.55, 0.58]
        } else {
            hash_colour(b + 1).map(srgb_to_linear)
        }
    };
    write_png(
        &format!("{prefix}_bodies.png"),
        opt.png_size,
        &draw(w, opt, &bodies),
    )?;
    let types = |i: usize| -> [f32; 3] {
        let a = w.cells[i].a;
        [0, 1, 2].map(|k| srgb_to_linear(0.5 + 0.5 * a[k]))
    };
    write_png(
        &format!("{prefix}_types.png"),
        opt.png_size,
        &draw(w, opt, &types),
    )?;
    let mut sq: Vec<f32> = w.squeeze.clone();
    let mut te: Vec<f32> = w.tension.clone();
    sq.sort_by(f32::total_cmp);
    te.sort_by(f32::total_cmp);
    let sq95 = percentile(&sq, 0.95).unwrap_or(1.0).max(1e-3);
    let te95 = percentile(&te, 0.95).unwrap_or(1.0).max(1e-3);
    eprintln!(
        "stress picture: red = squeeze / {sq95:.3}, blue = tension / {te95:.3} (95th percentiles)"
    );
    let stress = |i: usize| -> [f32; 3] {
        let (s, t) = (
            (w.squeeze[i] / sq95).min(1.0),
            (w.tension[i] / te95).min(1.0),
        );
        [
            srgb_to_linear(0.12 + 0.88 * s),
            srgb_to_linear(0.12 + 0.3 * s.min(t)),
            srgb_to_linear(0.12 + 0.88 * t),
        ]
    };
    write_png(
        &format!("{prefix}_stress.png"),
        opt.png_size,
        &draw(w, opt, &stress),
    )?;
    Ok(())
}

// ------------------------------------------------------------------------------------------------

fn parse_threshold(s: &str) -> Result<Option<f32>> {
    Ok(if s == "contact" {
        None
    } else {
        Some(s.parse().with_context(|| format!("threshold {s:?}"))?)
    })
}

/// The command line of `sim-server tissue-metrics` and of the `tissue_metrics` example, without
/// the program name.
pub fn cli(args: impl IntoIterator<Item = String>) -> Result<()> {
    let mut files = Vec::new();
    let mut summary_only = false;
    let mut out = None;
    let mut opt = Options {
        thresholds: vec![None, Some(0.0), Some(0.25), Some(0.5)],
        png_threshold: Some(0.25),
        min_body: 20,
        max_body: 2000,
        png: None,
        png_size: 2048,
        crop: None,
    };
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--out" => out = Some(value()?),
            "--summary" => summary_only = true,
            "--png" => opt.png = Some(value()?),
            "--png-size" => opt.png_size = value()?.parse()?,
            "--png-threshold" => opt.png_threshold = parse_threshold(&value()?)?,
            "--thresholds" => {
                opt.thresholds = value()?
                    .split(',')
                    .map(parse_threshold)
                    .collect::<Result<_>>()?
            }
            "--body-range" => {
                let v = value()?;
                let (lo, hi) = v.split_once(',').context("--body-range MIN,MAX")?;
                (opt.min_body, opt.max_body) = (lo.parse()?, hi.parse()?);
            }
            "--crop" => {
                let v: Vec<f32> = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()?;
                let [x, y, s] = v[..] else {
                    bail!("--crop CX,CY,SIZE in texels")
                };
                opt.crop = Some([x, y, s]);
            }
            s if s.starts_with("--") => bail!("unknown option {s}"),
            _ => files.push(PathBuf::from(arg)),
        }
    }
    if files.is_empty() || files.len() > 2 {
        bail!(
            "usage: tissue_metrics <checkpoint.flf> [later.flf] [--out x.json] [--png prefix] ..."
        );
    }
    if !opt.thresholds.contains(&opt.png_threshold) {
        opt.thresholds.push(opt.png_threshold);
    }

    let worlds: Vec<World> = files
        .iter()
        .map(|p| World::load(p))
        .collect::<Result<_>>()?;
    let analyses: Vec<Vec<Analysis>> = worlds
        .iter()
        .map(|w| {
            opt.thresholds
                .iter()
                .map(|&t| analyse(w, t, &opt))
                .collect()
        })
        .collect();

    let mut result = json!({
        "definitions": {
            "body_range": [opt.min_body, opt.max_body],
            "bond": "contact (s < reach) with affinity > threshold; 'contact' ignores affinity",
            "surface_gap_deg": 130,
        },
        "worlds": worlds.iter().zip(&analyses).map(|(w, a)| {
            let mut j = world_json(w);
            j["thresholds"] = Value::Array(a.iter().map(|x| x.json.clone()).collect());
            j
        }).collect::<Vec<_>>(),
    });
    if worlds.len() == 2 {
        if worlds[0].seed != worlds[1].seed || worlds[0].preset != worlds[1].preset {
            eprintln!("warning: the two checkpoints do not look like the same run");
        }
        result["motion"] = motion_json(&worlds[0], &worlds[1], &opt, &analyses[0], &analyses[1]);
    }

    if let Some(prefix) = &opt.png {
        let w = worlds.last().unwrap();
        let k = opt
            .thresholds
            .iter()
            .position(|&t| t == opt.png_threshold)
            .unwrap();
        pictures(w, &opt, &analyses.last().unwrap()[k], prefix)?;
    }

    let text = if summary_only {
        serde_json::to_string_pretty(&summary(&result))?
    } else {
        serde_json::to_string_pretty(&result)?
    };
    match out {
        Some(path) => {
            std::fs::write(&path, text).with_context(|| format!("cannot write {path}"))?
        }
        None => println!("{text}"),
    }
    Ok(())
}

/// A flat digest of a full result, for sweeps: the last world at threshold 0.25 while adhesion is
/// on, else at `contact`, and the motion between the two checkpoints if there are two.
pub fn summary(result: &Value) -> Value {
    let Some(world) = result["worlds"].as_array().and_then(|w| w.last()) else {
        return Value::Null;
    };
    let label = if world["adhesion_on"].as_bool() == Some(true) {
        "0.25"
    } else {
        "contact"
    };
    let pick = |list: &Value| -> Value {
        list.as_array()
            .and_then(|l| l.iter().find(|t| t["threshold"] == label))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let t = pick(&world["thresholds"]);
    let d = &t["discrete_bodies"];
    let mut out = json!({
        "threshold": label,
        "live": world["live"],
        "contacts_per_cell": world["contacts_per_cell"],
        "eff_types": world["eff_types"],
        "loner_share": t["loner_share"],
        "small_share": t["small_share"],
        "organism_share": t["organism_share"],
        "discrete_share": t["discrete_share"],
        "largest_share": t["largest_share"],
        "median_body_of_a_cell": t["median_body_of_a_cell"],
        "discrete_bodies": d["bodies"],
        "body_eff_types": d["eff_types"],
        "multi_type_share": d["multi_type_share"],
        "compartmented_share": d["compartmented_share"],
        "compartments_moran": d["compartments_moran"],
        "surface_share": d["surface_share"],
        "surface_type_shift": d["surface_type_shift"],
    });
    let motion = &result["motion"];
    if motion.is_object() {
        let b = pick(&motion["bodies"]);
        let fate = &b["discrete_body_fate"];
        for (key, value) in [
            ("ticks_between", motion["ticks_between"].clone()),
            ("survivor_share", motion["survivor_share_of_first"].clone()),
            (
                "cell_move_dc_median",
                motion["cell_move_dc"]["median"].clone(),
            ),
            (
                "survivor_drift_dc_median",
                b["survivor_drift_dc_median"].clone(),
            ),
            (
                "internal_flow_dc_median",
                b["internal_flow_dc_median"].clone(),
            ),
            ("persisted_share", fate["persisted"]["cell_share"].clone()),
            ("split_share", fate["split"]["cell_share"].clone()),
            ("merged_share", fate["merged"]["cell_share"].clone()),
            ("dissolved_share", fate["dissolved"]["cell_share"].clone()),
            ("lost_share", fate["lost"]["cell_share"].clone()),
        ] {
            out[key] = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [f32; 4] = [0.9, 0.0, 0.0, 0.0];
    const GREEN: [f32; 4] = [0.0, 0.9, 0.0, 0.0];

    fn options() -> Options {
        Options {
            thresholds: vec![None, Some(0.0), Some(0.25)],
            png_threshold: Some(0.25),
            min_body: 20,
            max_body: 2000,
            png: None,
            png_size: 64,
            crop: None,
        }
    }

    /// A 12 x 12 hexagonal block one cell diameter apart; `kind(i, j)` gives the adhesion values.
    fn block(cells: &mut Vec<Live>, origin: [f32; 2], kind: impl Fn(usize, usize) -> [f32; 4]) {
        for j in 0..12 {
            for i in 0..12 {
                cells.push(Live {
                    id: cells.len() as u32 + 1,
                    pos: [
                        origin[0] + i as f32 + 0.5 * (j % 2) as f32,
                        origin[1] + j as f32 * 0.866,
                    ],
                    speed: 0.0,
                    energy: 1.0,
                    age: 0.0,
                    a: kind(i, j),
                });
            }
        }
    }

    fn world(shift: f32, tick: u32) -> World {
        let mut cells = Vec::new();
        // Two compartments side by side, and the two kinds mixed like a chess board; the second
        // block sits across the edge of the torus.
        block(
            &mut cells,
            [20.0, 20.0],
            |i, _| if i < 6 { RED } else { GREEN },
        );
        block(&mut cells, [122.0, 70.0], |i, j| {
            if (i + j) % 2 == 0 { RED } else { GREEN }
        });
        cells.push(Live {
            id: 9999,
            pos: [64.0, 110.0],
            speed: 0.0,
            energy: 1.0,
            age: 0.0,
            a: RED,
        });
        for c in &mut cells {
            c.pos[0] = (c.pos[0] + shift).rem_euclid(128.0);
        }
        let config = SimConfig {
            grid_size: 128,
            cell_diameter_texels: 1.0,
            adhesion: true,
            ..SimConfig::default()
        };
        World::new(Path::new("test"), config, "test".into(), 1, tick, cells)
    }

    #[test]
    fn bodies_types_and_compartments() {
        let w = world(0.0, 0);
        let opt = options();
        // Red and green meet at the base affinity 0.25: bonded above 0, not above 0.25.
        let at = |t| analyse(&w, t, &opt).json;
        let zero = at(Some(0.0));
        assert_eq!(zero["bodies"], 3);
        assert_eq!(zero["largest_share"], r3(144.0 / 289.0));
        assert_eq!(zero["loner_share"], r3(1.0 / 289.0));
        assert_eq!(zero["discrete_share"], r3(288.0 / 289.0));
        let bodies = zero["largest_bodies"].as_array().unwrap();
        let moran: Vec<f64> = bodies
            .iter()
            .map(|b| b["compartments_moran"].as_f64().unwrap())
            .collect();
        let sorted = moran.iter().copied().fold(f64::MIN, f64::max);
        assert!(sorted > 0.6, "compartments {moran:?}");
        assert!(
            moran.iter().copied().fold(f64::MAX, f64::min) < -0.3,
            "mixed {moran:?}"
        );
        for b in bodies {
            assert!((b["eff_types"].as_f64().unwrap() - 2.0).abs() < 0.01);
            assert!(
                !b["wraps"].as_bool().unwrap(),
                "the block across the edge is one piece"
            );
            // The top and bottom rows and the outer cells of the side rows (34 of 144); the cells
            // on the zigzag sides between them see a gap of only 120 degrees.
            assert_eq!(b["surface_share"], r3(34.0 / 144.0));
        }
        // Above 0.25 the compartments come apart and the chess board falls into short strands.
        let strict = at(Some(0.25));
        assert_eq!(strict["largest_share"], r3(72.0 / 289.0));
        assert_eq!(strict["discrete_share"], r3(144.0 / 289.0));
        // Contact ignores the affinity.
        assert_eq!(at(None)["bodies"], 3);
    }

    #[test]
    fn motion_follows_cells_across_the_edge() {
        let (a, b) = (world(0.0, 100), world(9.0, 400));
        let opt = options();
        let aa: Vec<Analysis> = opt
            .thresholds
            .iter()
            .map(|&t| analyse(&a, t, &opt))
            .collect();
        let ba: Vec<Analysis> = opt
            .thresholds
            .iter()
            .map(|&t| analyse(&b, t, &opt))
            .collect();
        let m = motion_json(&a, &b, &opt, &aa, &ba);
        assert_eq!(m["ticks_between"], 300.0);
        assert_eq!(m["survivors"], 289);
        assert_eq!(m["cell_move_dc"]["median"], r3(9.0));
        let zero = &m["bodies"][1];
        assert_eq!(
            zero["discrete_body_fate"]["persisted"]["cell_share"],
            r3(1.0)
        );
        assert_eq!(zero["centre_move_dc_median"], r3(9.0));
        assert_eq!(zero["survivor_drift_dc_median"], r3(9.0));
        assert_eq!(zero["internal_flow_dc_median"], r3(0.0));
    }

    #[test]
    fn summary_picks_the_threshold_by_adhesion() {
        let w = world(0.0, 0);
        let opt = options();
        let mut j = world_json(&w);
        j["thresholds"] = Value::Array(
            opt.thresholds
                .iter()
                .map(|&t| analyse(&w, t, &opt).json)
                .collect(),
        );
        let s = summary(&json!({"worlds": [j.clone()]}));
        assert_eq!(s["threshold"], "0.25");
        assert_eq!(s["discrete_share"], r3(144.0 / 289.0));
        j["adhesion_on"] = json!(false);
        assert_eq!(summary(&json!({"worlds": [j]}))["threshold"], "contact");
    }
}
