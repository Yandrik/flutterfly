//! Size and wiring of the shared developmental network, and the WGSL that is generated from it.
//!
//! Every cell in the world executes the same `RNN_INPUTS -> H leaky tanh -> RNN_OUTPUTS` network
//! with full-`f32` weights stored in a single uniform buffer (`WorldWeights`, <= 32 KiB even at 64
//! dense neurons). Neurons are handled four at a time ("groups"), matching `vec4<f32>` ALU lanes.
//!
//! Sizes are baked into the shaders as fully unrolled code so hidden activations live in registers
//! and every weight index is a compile-time constant. Changing the shape recompiles the pipelines
//! and reallocates the uniform buffer and `hidden_ext`.

use anyhow::{Context, Result, ensure};

use crate::layout::{CELL_HIDDEN, RNN_INPUTS, RNN_OUTPUTS};

/// Largest network the single-pass shader supports.
pub const MAX_RNN_HIDDEN: u32 = 64;
/// Default hidden neuron count for shared developmental DNA.
pub const DEFAULT_RNN_HIDDEN: u32 = 16;
/// Default fan-in; networks up to this size are fully connected.
const DEFAULT_FAN_IN: u32 = 32;
/// WebGPU guaranteed minimum `max_uniform_buffer_binding_size` (64 KiB).
pub const MAX_UNIFORM_BYTES: u32 = 65_536;

/// `vec4<f32>` row offsets of one shared genome, in order.
pub(crate) struct Offsets {
    pub(crate) w_rec: u32,
    pub(crate) b_h: u32,
    pub(crate) b_leak: u32,
    pub(crate) w_out: u32,
    pub(crate) b_out: u32,
    pub(crate) total: u32,
}

/// Validated, resolved network shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RnnShape {
    hidden: u32,
    fan_in: u32,
}

impl Default for RnnShape {
    /// Default developmental network shape: `32 -> 16 (dense) -> 24`.
    fn default() -> Self {
        Self {
            hidden: DEFAULT_RNN_HIDDEN,
            fan_in: DEFAULT_RNN_HIDDEN,
        }
    }
}

impl std::fmt::Display for RnnShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} neurons with fan-in {}", self.hidden, self.fan_in)
    }
}

impl RnnShape {
    /// `fan_in = 0` picks the default wiring for the size.
    pub fn new(hidden: u32, fan_in: u32) -> Result<Self> {
        ensure!(
            (8..=MAX_RNN_HIDDEN).contains(&hidden) && hidden % 8 == 0,
            "rnn_hidden ({hidden}) must be a multiple of 8 in [8, {MAX_RNN_HIDDEN}]"
        );
        let fan_in = match fan_in {
            0 => hidden.min(DEFAULT_FAN_IN),
            n => n,
        };
        ensure!(
            (4..=hidden).contains(&fan_in) && fan_in % 4 == 0,
            "rnn_fan_in ({fan_in}) must be 0 (automatic) or a multiple of 4 in [4, rnn_hidden = {hidden}]"
        );
        let shape = Self { hidden, fan_in };
        let bytes = shape.weight_vec4s() * 16;
        ensure!(
            bytes <= MAX_UNIFORM_BYTES,
            "{shape} needs {bytes} bytes of shared weights, exceeding {MAX_UNIFORM_BYTES}"
        );
        Ok(shape)
    }

    pub fn hidden(self) -> u32 {
        self.hidden
    }

    pub fn fan_in(self) -> u32 {
        self.fan_in
    }

    /// Number of `vec4<f32>` entries in the shared `WorldWeights` uniform buffer.
    pub fn weight_vec4s(self) -> u32 {
        self.offsets().total
    }

    /// Words per cell in the `hidden_ext` buffer: activations that do not fit into `Cell`.
    pub fn hidden_ext_words(self) -> u32 {
        (self.hidden - CELL_HIDDEN) / 2
    }

    fn groups(self) -> u32 {
        self.hidden / 4
    }

    fn taps(self) -> u32 {
        self.fan_in / 4
    }

    pub(crate) fn offsets(self) -> Offsets {
        let w_rec = self.hidden * (RNN_INPUTS / 4);
        let b_h = w_rec + self.hidden * self.taps();
        let b_leak = b_h + self.groups();
        let w_out = b_leak + self.groups();
        let b_out = w_out + RNN_OUTPUTS * self.groups();
        Offsets {
            w_rec,
            b_h,
            b_leak,
            w_out,
            b_out,
            total: b_out + RNN_OUTPUTS / 4,
        }
    }

    /// Groups that the neurons of `group` listen to, in weight order.
    ///
    /// Sparse networks use the group itself plus power-of-two distances around a ring, so signals
    /// cross the whole network in logarithmically many ticks without a stored index table.
    pub(crate) fn sources(self, group: u32) -> Vec<u32> {
        let (groups, taps) = (self.groups(), self.taps() as usize);
        if taps == groups as usize {
            return (0..groups).collect();
        }
        let powers = std::iter::successors(Some(1u32), |d| Some(d * 2)).take_while(|&d| d < groups);
        let mut distances: Vec<u32> = std::iter::once(0).chain(powers).collect();
        let rest: Vec<u32> = (0..groups).filter(|d| !distances.contains(d)).collect();
        distances.extend(rest);
        distances.truncate(taps);
        distances.iter().map(|d| (group + d) % groups).collect()
    }
}

/// Specializes a compute shader: replaces its `RNN` block, if it has one, by code for `shape`.
pub(crate) fn specialize(name: &str, source: &str, shape: RnnShape) -> Result<String> {
    let generated = match name {
        "cell_sense_rnn.wgsl" => sense_block(shape),
        "lifecycle_apply.wgsl" => apply_block(shape),
        _ => return Ok(source.to_owned()),
    };
    let start = source
        .find(BEGIN)
        .with_context(|| format!("{name} has no `{BEGIN}` marker"))?;
    let length = source[start..]
        .find(END)
        .with_context(|| format!("{name} has no `{END}` marker"))?;
    Ok([&source[..start], &generated, &source[start + length..]].concat())
}

const BEGIN: &str = "// BEGIN RNN\n";
const END: &str = "// END RNN\n";
const NOTE: &str = "\
// Generated by rnn.rs for the configured network and replaced when the shader is compiled; the
// copy in this file is the default network. Edit the generator, not this block.
";

fn join(items: impl IntoIterator<Item = String>, separator: &str) -> String {
    items.into_iter().collect::<Vec<_>>().join(separator)
}

fn input_field(index: u32) -> char {
    (b'a' + index as u8) as char
}

fn apply_block(shape: RnnShape) -> String {
    format!(
        "{BEGIN}{NOTE}\
         // Groups of four neurons kept in `hidden_ext` (the first two live in `Cell`).\n\
         const EXT_GROUPS: u32 = {}u;\n",
        shape.hidden_ext_words() / 2,
    )
}

fn sense_block(shape: RnnShape) -> String {
    let (hidden, groups, taps) = (shape.hidden, shape.groups(), shape.taps());
    let in_groups = RNN_INPUTS / 4;
    let out_groups = RNN_OUTPUTS / 4;
    let at = shape.offsets();
    // Sums over more neurons get proportionally smaller weights, keeping random drive independent
    // of network width.
    let gain = |n: u32| (CELL_HIDDEN as f32 / n as f32).sqrt();

    let mut s = format!("{BEGIN}{NOTE}");
    let mut line = |text: String| {
        s.push_str(&text);
        s.push('\n');
    };
    line(format!(
        "// {RNN_INPUTS} inputs -> {hidden} leaky tanh (fan-in {}) -> {RNN_OUTPUTS} outputs, {} vec4<f32> shared weights.",
        shape.fan_in, at.total
    ));
    for (name, value) in [
        ("WEIGHT_VEC4S", at.total),
        ("W_IN", 0),
        ("W_REC", at.w_rec),
        ("B_H", at.b_h),
        ("B_LEAK", at.b_leak),
        ("W_OUT", at.w_out),
        ("B_OUT", at.b_out),
    ] {
        line(format!("const {name}: u32 = {value}u;"));
    }
    line(format!("const GAIN_REC: f32 = {:?};", gain(shape.fan_in)));
    line(format!("const GAIN_OUT: f32 = {:?};\n", gain(hidden)));

    line("struct WorldWeights {".into());
    line("    w: array<vec4<f32>, WEIGHT_VEC4S>,".into());
    line("}\n".into());

    line("fn w4(word: u32) -> vec4<f32> {".into());
    line("    return world_weights.w[word];".into());
    line("}\n".into());

    line("struct Inputs {".into());
    let fields = join(
        (0..in_groups).map(|i| format!("{}: vec4<f32>", input_field(i))),
        ", ",
    );
    line(format!("    {fields},"));
    line("}\n".into());

    line("struct Hidden {".into());
    (0..groups).for_each(|g| line(format!("    v{g}: vec4<f32>,")));
    line("}\n".into());

    // State access: eight activations in `Cell`, the rest structure-of-arrays in `hidden_ext`.
    line("fn load_hidden(packed: vec4<u32>, slot: u32) -> Hidden {".into());
    line("    return Hidden(".into());
    for g in 0..groups {
        let [a, b] = if g < CELL_HIDDEN / 4 {
            [["x", "y"], ["z", "w"]][g as usize].map(|c| format!("packed.{c}"))
        } else {
            let word = (g - CELL_HIDDEN / 4) * 2;
            [word, word + 1].map(|w| format!("hidden_ext[{w}u * u.max_cells + slot]"))
        };
        line(format!(
            "        vec4<f32>(unpack2x16snorm({a}), unpack2x16snorm({b})),"
        ));
    }
    line("    );\n}\n".into());

    line("// Writes the activations that do not fit into `Cell` and returns those that do.".into());
    line("fn store_hidden(h: Hidden, slot: u32) -> vec4<u32> {".into());
    for g in CELL_HIDDEN / 4..groups {
        for (i, pair) in ["xy", "zw"].into_iter().enumerate() {
            let word = (g - CELL_HIDDEN / 4) * 2 + i as u32;
            line(format!(
                "    hidden_ext[{word}u * u.max_cells + slot] = pack2x16snorm(h.v{g}.{pair});"
            ));
        }
    }
    line("    return vec4<u32>(".into());
    line(
        "        pack2x16snorm(h.v0.xy), pack2x16snorm(h.v0.zw), pack2x16snorm(h.v1.xy), pack2x16snorm(h.v1.zw),"
            .into(),
    );
    line("    );\n}\n".into());

    line("fn non_finite_hidden(h: Hidden) -> bool {".into());
    let checks = (0..groups).map(|g| format!("non_finite4(h.v{g})"));
    line(format!("    return {};", join(checks, "\n        || ")));
    line("}\n".into());

    let args = |n: u32, prefix: &str| join((0..n).map(|i| format!("{prefix}{i}: vec4<f32>")), ", ");
    let word = |base: &str, i: u32| match i {
        0 => base.to_owned(),
        _ => format!("{base} + {i}u"),
    };

    line("// Input drive of neuron `n`; `r*` are the groups it listens to.".into());
    line(format!(
        "fn hidden_drive(n: u32, x: Inputs, {}) -> f32 {{",
        args(taps, "r")
    ));
    line(format!("    let i = W_IN + n * {in_groups}u;"));
    line(format!("    let r = W_REC + n * {taps}u;"));
    let inputs = (0..in_groups).map(|i| format!("dot(w4({}), x.{})", word("i", i), input_field(i)));
    let recurrent = (0..taps).map(|t| format!("dot(w4({}), r{t})", word("r", t)));
    line(format!(
        "    return {};",
        join(inputs.chain(recurrent), "\n        + ")
    ));
    line("}\n".into());

    line(format!("fn output(o: u32, {}) -> f32 {{", args(groups, "h")));
    line(format!("    let i = W_OUT + o * {groups}u;"));
    let terms = (0..groups).map(|g| format!("dot(w4({}), h{g})", word("i", g)));
    line(format!("    return {};", join(terms, "\n        + ")));
    line("}\n".into());

    line("struct Thought {".into());
    line("    h: Hidden,".into());
    line("    activity: f32,  // mean |dh|".into());
    for y in 0..out_groups {
        line(format!("    y{y}: vec4<f32>,"));
    }
    line("}\n".into());

    line("fn think(x: Inputs, h: Hidden) -> Thought {".into());
    (0..groups).for_each(|g| line(format!("    let r{g} = h.v{g} * GAIN_REC;")));
    for g in 0..groups {
        let sources = join(shape.sources(g).iter().map(|s| format!("r{s}")), ", ");
        let drives = (g * 4..g * 4 + 4)
            .map(|n| format!("        hidden_drive({n}u, x, {sources}),\n"));
        line(format!(
            "    let z{g} = act(w4({}) + vec4<f32>(\n{}    ));",
            word("B_H", g),
            join(drives, "")
        ));
    }
    for g in 0..groups {
        line(format!(
            "    let d{g} = (1.0 / (1.0 + exp(-w4({})))) * (z{g} - h.v{g});",
            word("B_LEAK", g)
        ));
    }
    line("    var t: Thought;".into());
    (0..groups).for_each(|g| line(format!("    t.h.v{g} = h.v{g} + d{g};")));
    let sums = (0..groups).map(|g| format!("dot(abs(d{g}), vec4<f32>(1.0))"));
    line(format!(
        "    t.activity = ({}) * {:?};",
        join(sums, "\n        + "),
        1.0 / hidden as f32
    ));
    (0..groups).for_each(|g| line(format!("    let h{g} = t.h.v{g} * GAIN_OUT;")));
    let state = join((0..groups).map(|g| format!("h{g}")), ", ");
    for y in 0..out_groups {
        let outputs = (y * 4..y * 4 + 4).map(|o| format!("        output({o}u, {state}),\n"));
        line(format!(
            "    t.y{y} = w4({}) + vec4<f32>(\n{}    );",
            word("B_OUT", y),
            join(outputs, "")
        ));
    }
    line("    return t;\n}".into());
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    const SENSE: &str = include_str!("../shaders/cell_sense_rnn.wgsl");
    const APPLY: &str = include_str!("../shaders/lifecycle_apply.wgsl");

    #[test]
    fn shape_limits_and_defaults() {
        let default = RnnShape::default();
        assert_eq!(RnnShape::new(16, 0).unwrap(), default);
        assert_eq!((default.weight_vec4s(), default.hidden_ext_words()), (302, 4));
        assert_eq!(RnnShape::new(8, 0).unwrap().weight_vec4s(), 138);
        for (hidden, fan_in) in [(32, 32), (40, 32), (64, 32)] {
            assert_eq!(RnnShape::new(hidden, 0).unwrap().fan_in(), fan_in);
        }
        let dense = RnnShape::new(64, 64).unwrap();
        assert_eq!((dense.fan_in(), dense.weight_vec4s()), (64, 1958));
        assert_eq!(dense.hidden_ext_words(), 28);
        assert_eq!(RnnShape::new(64, 32).unwrap().weight_vec4s(), 1446);
        assert!(dense.weight_vec4s() * 16 <= MAX_UNIFORM_BYTES);
        for (hidden, fan_in) in [(0, 0), (4, 0), (12, 0), (72, 0), (16, 2), (16, 6), (16, 20)] {
            assert!(RnnShape::new(hidden, fan_in).is_err(), "{hidden} {fan_in}");
        }
    }

    #[test]
    fn sparse_wiring_is_distinct_and_reaches_every_neuron() {
        for hidden in (8..=MAX_RNN_HIDDEN).step_by(8) {
            for fan_in in (8..=hidden).step_by(4) {
                let shape = RnnShape::new(hidden, fan_in).unwrap();
                let mut reached = vec![0u32];
                for _ in 0..shape.groups() {
                    for group in reached.clone() {
                        let sources = shape.sources(group);
                        assert_eq!(sources.len() as u32, fan_in / 4);
                        for (i, s) in sources.iter().enumerate() {
                            assert!(*s < shape.groups() && !sources[..i].contains(s));
                            if !reached.contains(s) {
                                reached.push(*s);
                            }
                        }
                    }
                }
                assert_eq!(reached.len() as u32, shape.groups(), "{shape}");
            }
        }
    }

    #[test]
    fn shader_files_contain_the_default_network() {
        for (name, source) in [("cell_sense_rnn.wgsl", SENSE), ("lifecycle_apply.wgsl", APPLY)] {
            let generated = specialize(name, source, RnnShape::default()).unwrap();
            if std::env::var_os("UPDATE_SHADERS").is_some() {
                let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");
                std::fs::write(format!("{dir}/{name}"), &generated).unwrap();
                continue;
            }
            assert!(
                generated == source,
                "the RNN block of {name} is stale; rerun this test with UPDATE_SHADERS=1"
            );
        }
        assert!(specialize("cell_sense_rnn.wgsl", "no markers", RnnShape::default()).is_err());
    }

    #[test]
    fn every_size_generates_valid_wgsl() {
        for hidden in (8..=MAX_RNN_HIDDEN).step_by(8) {
            for fan_in in [4, 8, hidden / 2, hidden] {
                let shape = RnnShape::new(hidden, fan_in).unwrap();
                for (name, source) in
                    [("cell_sense_rnn.wgsl", SENSE), ("lifecycle_apply.wgsl", APPLY)]
                {
                    let source = specialize(name, source, shape).unwrap();
                    let module = naga::front::wgsl::parse_str(&source)
                        .unwrap_or_else(|e| panic!("{shape}: {}", e.emit_to_string(&source)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{shape}: {e:?}"));
                }
            }
        }
    }
}
