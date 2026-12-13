//! Size and wiring of the per-cell network, and the WGSL that is generated from it.
//!
//! The network is `24 + 8 inputs -> H leaky tanh -> 16 + 4 outputs` with int8 weights. Neurons are
//! handled four at a time ("groups"), matching the four weights in a word and the `vec4` ALU. Each
//! neuron listens to `fan_in` neurons, i.e. `fan_in / 4` whole groups.
//!
//! The 8 contact inputs and 4 adhesion outputs were added later. Their weights follow the core
//! block, whose layout, random streams and arithmetic are untouched: a genome from before is the
//! prefix of a current one, and with zeros behind it the network computes exactly what it did.
//!
//! Sizes are baked into the shaders as fully unrolled code instead of being read from a uniform:
//! that keeps the hidden state in registers and every weight address a compile-time offset. Changing
//! the shape therefore recompiles the pipelines and reallocates the genomes.

use anyhow::{Context, Result, ensure};

use crate::layout::{
    CELL_HIDDEN, RNN_ADHESION_OUTPUTS, RNN_CONTACT_INPUTS, RNN_INPUTS, RNN_OUTPUTS, WEIGHT_SCALE,
};

/// Extra sensor and action lanes present only in the phase-2 materials network.
pub const RNN_MATERIAL_INPUTS: u32 = 8;
pub const RNN_MATERIAL_OUTPUTS: u32 = 4;

/// Largest network the single-pass shader supports.
pub const MAX_RNN_HIDDEN: u32 = 256;
/// Default fan-in; networks up to this size are fully connected.
const DEFAULT_FAN_IN: u32 = 32;

/// PRNG stream of genome word `word`. Words below 0x1000 use their index, as they always have, so
/// runs of smaller networks replay unchanged; the words of larger genomes move to the top half of
/// the stream space, clear of the other streams (all below 0x8000_0000). Mirrored in
/// `lifecycle_apply.wgsl`.
pub(crate) fn weight_stream(word: u32) -> u32 {
    if word < 0x1000 {
        word
    } else {
        word | 0x8000_0000
    }
}

/// Word rows of one genome, in order.
pub(crate) struct Offsets {
    pub(crate) w_rec: u32,
    pub(crate) b_h: u32,
    pub(crate) b_leak: u32,
    pub(crate) w_out: u32,
    pub(crate) b_out: u32,
    /// Words of the core block, i.e. of a genome from before contact adhesion.
    pub(crate) core: u32,
    /// Weights of the contact inputs, two words per neuron.
    pub(crate) x_in: u32,
    /// Weights of the adhesion outputs, one word per output and group.
    pub(crate) x_out: u32,
    /// Biases of the adhesion outputs.
    pub(crate) x_b: u32,
    /// The enzyme genes (one word of 32 bits), in worlds with materials only; otherwise `total`.
    pub(crate) enzymes: u32,
    /// Weights of the eight materials inputs, two words per neuron.
    pub(crate) m_in: u32,
    /// Weights of the four materials outputs, one word per output and group.
    pub(crate) m_out: u32,
    /// Biases of the materials outputs.
    pub(crate) m_b: u32,
    pub(crate) total: u32,
}

/// Validated, resolved network shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RnnShape {
    hidden: u32,
    fan_in: u32,
    /// Worlds with materials append one word of enzyme genes to every genome.
    enzymes: bool,
    /// Phase-2 materials I/O block. Kept separate so phase-1 material genomes remain readable.
    materials_io: bool,
}

impl Default for RnnShape {
    /// The original fixed network; also the shape of files that predate configurable sizes.
    fn default() -> Self {
        Self {
            hidden: CELL_HIDDEN,
            fan_in: CELL_HIDDEN,
            enzymes: false,
            materials_io: false,
        }
    }
}

impl std::fmt::Display for RnnShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} neurons with fan-in {}", self.hidden, self.fan_in)?;
        if self.enzymes {
            write!(f, " and enzyme genes")?;
        }
        if self.materials_io {
            write!(f, " and materials I/O")?;
        }
        Ok(())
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
        Ok(Self {
            hidden,
            fan_in,
            enzymes: false,
            materials_io: false,
        })
    }

    /// The same network with (or without) the enzyme word of worlds with materials.
    pub fn with_enzymes(self, enzymes: bool) -> Self {
        Self {
            enzymes,
            materials_io: false,
            ..self
        }
    }

    /// Adds the phase-2 materials sensors and actions after the enzyme word.
    pub fn with_materials(self, enabled: bool) -> Self {
        Self {
            enzymes: enabled || self.enzymes,
            materials_io: enabled,
            ..self
        }
    }

    /// Whether genomes include the enzyme gene word.
    pub fn enzymes(self) -> bool {
        self.enzymes
    }

    /// Whether this shape has the phase-2 eight-input/four-output materials block.
    pub fn materials_io(self) -> bool {
        self.materials_io
    }

    /// Whether an older or narrower genome can be extended by appending zero weights.
    pub fn can_zero_pad_to(self, target: Self) -> bool {
        self.hidden == target.hidden
            && self.fan_in == target.fan_in
            && self.weight_words() <= target.weight_words()
            && (!self.enzymes || target.enzymes)
            && (!self.materials_io || target.materials_io)
    }

    /// Extends a compatible older genome with zero weights. Existing words stay in place; the
    /// phase-2 block follows the phase-1 enzyme word.
    pub fn zero_pad_genome(self, target: Self, genome: &[u32]) -> Result<Vec<u32>> {
        ensure!(
            self.can_zero_pad_to(target),
            "cannot zero-pad a genome from {self} to {target}"
        );
        ensure!(
            genome.len() == self.weight_words() as usize,
            "genome has {} words, expected {} for {self}",
            genome.len(),
            self.weight_words()
        );
        let mut converted = vec![0; target.weight_words() as usize];
        converted[..genome.len()].copy_from_slice(genome);
        Ok(converted)
    }

    /// Genome word that holds the enzyme genes, if there is one.
    pub fn enzyme_word(self) -> Option<u32> {
        self.enzymes.then(|| self.offsets().enzymes)
    }

    pub fn hidden(self) -> u32 {
        self.hidden
    }

    pub fn fan_in(self) -> u32 {
        self.fan_in
    }

    /// Packed `u32` words per genome (four int8 weights each).
    pub fn weight_words(self) -> u32 {
        self.offsets().total
    }

    /// Words of the core block: the genome size before contact adhesion, and what older files hold.
    pub fn core_weight_words(self) -> u32 {
        self.offsets().core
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
        let core = b_out + RNN_OUTPUTS / 4;
        let x_out = core + self.hidden * (RNN_CONTACT_INPUTS / 4);
        let x_b = x_out + RNN_ADHESION_OUTPUTS * self.groups();
        let enzymes = x_b + RNN_ADHESION_OUTPUTS / 4;
        let m_in = enzymes + u32::from(self.enzymes);
        let m_out = m_in
            + if self.materials_io {
                self.hidden * (RNN_MATERIAL_INPUTS / 4)
            } else {
                0
            };
        let m_b = m_out
            + if self.materials_io {
                RNN_MATERIAL_OUTPUTS * self.groups()
            } else {
                0
            };
        Offsets {
            w_rec,
            b_h,
            b_leak,
            w_out,
            b_out,
            core,
            x_in: core,
            x_out,
            x_b,
            enzymes,
            m_in,
            m_out,
            m_b,
            total: m_b + u32::from(self.materials_io),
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

/// Specializes a compute shader: replaces its `RNN` block, if it has one, by code for `shape`, and
/// keeps the material code only in worlds with materials (see [`select_materials`]).
pub(crate) fn specialize(name: &str, source: &str, shape: RnnShape) -> Result<String> {
    let source = replace_rnn_block(name, source, shape)?;
    select_materials(name, &source, shape.materials_io)
}

/// Replaces the `RNN` block of `source`, if the shader has one, by code for `shape`.
fn replace_rnn_block(name: &str, source: &str, shape: RnnShape) -> Result<String> {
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

const MATERIALS_BEGIN: &str = "// BEGIN MATERIALS";
const MATERIALS_ELSE: &str = "// ELSE MATERIALS";
const MATERIALS_END: &str = "// END MATERIALS";

/// Keeps the lines between `// BEGIN MATERIALS` and `// ELSE MATERIALS` (or `// END MATERIALS`)
/// only with materials on, and those between `// ELSE MATERIALS` and `// END MATERIALS` only with
/// them off. The marker lines themselves are dropped. Without materials a shader therefore is,
/// line for line, the code it was before materials existed, and binds nothing of them.
pub(crate) fn select_materials(name: &str, source: &str, materials: bool) -> Result<String> {
    #[derive(PartialEq)]
    enum Region {
        Outside,
        On,
        Off,
    }
    let mut region = Region::Outside;
    let mut out = String::with_capacity(source.len());
    for (number, line) in (1..).zip(source.split_inclusive('\n')) {
        let marker = line.trim();
        let unexpected = |what: &str| anyhow::anyhow!("{name}:{number}: unexpected `{what}`");
        match marker {
            MATERIALS_BEGIN if region == Region::Outside => region = Region::On,
            MATERIALS_ELSE if region == Region::On => region = Region::Off,
            MATERIALS_END if region != Region::Outside => region = Region::Outside,
            MATERIALS_BEGIN | MATERIALS_ELSE | MATERIALS_END => return Err(unexpected(marker)),
            _ => {
                let keep = match region {
                    Region::Outside => true,
                    Region::On => materials,
                    Region::Off => !materials,
                };
                if keep {
                    out.push_str(line);
                }
            }
        }
    }
    ensure!(
        region == Region::Outside,
        "{name}: `{MATERIALS_BEGIN}` without `{MATERIALS_END}`"
    );
    Ok(out)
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

fn apply_block(shape: RnnShape) -> String {
    format!(
        "{BEGIN}{NOTE}\
         const WEIGHT_WORDS: u32 = {}u;\n\
         // Words of the core network. Mutations are counted per this many words, as they were\n\
         // before the contact and adhesion weights followed them.\n\
         const CORE_WORDS: u32 = {}u;\n\
         // Groups of four neurons kept in `hidden_ext` (the first two live in `Cell`).\n\
         const EXT_GROUPS: u32 = {}u;\n{}",
        shape.weight_words(),
        shape.core_weight_words(),
        shape.hidden_ext_words() / 2,
        enzyme_const(shape),
    )
}

/// `ENZYME_WORD`, which only the material code of the shaders uses, in worlds with materials.
fn enzyme_const(shape: RnnShape) -> String {
    shape.enzyme_word().map_or_else(String::new, |word| {
        format!("// Genome word of the enzyme genes; no weight mutation touches it.\nconst ENZYME_WORD: u32 = {word}u;\n")
    })
}

fn sense_block(shape: RnnShape) -> String {
    let (hidden, groups, taps) = (shape.hidden, shape.groups(), shape.taps());
    let at = shape.offsets();
    // Sums over more neurons get proportionally smaller weights, which keeps the drive of randomly
    // initialized networks (and the effect of one mutation step relative to it) independent of size.
    let gain = |n: u32| (CELL_HIDDEN as f32 / n as f32).sqrt();

    let mut s = format!("{BEGIN}{NOTE}");
    let mut line = |text: String| {
        s.push_str(&text);
        s.push('\n');
    };
    let input_layout = if shape.materials_io {
        "24 + 8 contact + 8 materials inputs"
    } else {
        "24 + 8 inputs"
    };
    let output_layout = if shape.materials_io {
        "16 + 4 adhesion + 4 materials outputs"
    } else {
        "16 + 4 outputs"
    };
    line(format!(
        "// {input_layout} -> {hidden} leaky tanh (fan-in {}) -> {output_layout}, {} words per genome.",
        shape.fan_in, at.total
    ));
    for (name, value) in [
        ("W_IN", 0),
        ("W_REC", at.w_rec),
        ("B_H", at.b_h),
        ("B_LEAK", at.b_leak),
        ("W_OUT", at.w_out),
        ("B_OUT", at.b_out),
        ("X_IN", at.x_in),
        ("X_OUT", at.x_out),
        ("X_B", at.x_b),
    ] {
        line(format!("const {name}: u32 = {value}u;"));
    }
    let enzymes = enzyme_const(shape);
    if !enzymes.is_empty() {
        line(enzymes.trim_end().to_owned());
    }
    if shape.materials_io {
        line(format!(
            "const M_IN: u32 = {}u;\nconst M_OUT: u32 = {}u;\nconst M_B: u32 = {}u;",
            at.m_in, at.m_out, at.m_b
        ));
    }
    line(format!("const GAIN_REC: f32 = {:?};", gain(shape.fan_in)));
    line(format!("const GAIN_OUT: f32 = {:?};\n", gain(hidden)));

    // Unpacking dominates larger networks: converting the raw integers and scaling each finished sum
    // once is about 25% faster than normalizing every weight. The results differ in the last bit, so
    // the smallest network keeps the original arithmetic and with it bit-exact replays of old runs.
    line(
        "// Four weights; one word of all genomes is contiguous, so neighbouring threads share"
            .into(),
    );
    line("// cache lines.".into());
    line("fn w4(word: u32, local: u32) -> vec4<f32> {".into());
    let (open, close) = if hidden == CELL_HIDDEN {
        line(format!(
            "    return unpack4x8snorm(weights[word * shard.count + local]) * {WEIGHT_SCALE:?};"
        ));
        ("", "")
    } else {
        line("    return vec4<f32>(unpack4xI8(weights[word * shard.count + local]));".into());
        ("SCALE * (", ")")
    };
    line("}\n".into());
    if hidden != CELL_HIDDEN {
        line(format!("const SCALE: f32 = {WEIGHT_SCALE:?} / 127.0;\n"));
    }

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
        "fn hidden_drive(n: u32, local: u32, x: Inputs, {}) -> f32 {{",
        args(taps, "r")
    ));
    line(format!("    let i = W_IN + n * {}u;", RNN_INPUTS / 4));
    line(format!("    let r = W_REC + n * {taps}u;"));
    line(format!(
        "    let c = X_IN + n * {}u;",
        RNN_CONTACT_INPUTS / 4
    ));
    let inputs = (0u32..)
        .zip(["a", "b", "c", "d", "e", "f"])
        .map(|(i, c)| format!("dot(w4({}, local), x.{c})", word("i", i)));
    let recurrent = (0..taps).map(|t| format!("dot(w4({}, local), r{t})", word("r", t)));
    // Last, so that the sum up to here is formed exactly as before these inputs existed.
    let contact = (0u32..)
        .zip(["g", "h"])
        .map(|(i, c)| format!("dot(w4({}, local), x.{c})", word("c", i)));
    let material = if shape.materials_io {
        (0u32..)
            .zip(["i", "j"])
            .map(|(i, c)| format!("dot(w4({}, local), x.{c})", word("M_IN + n * 2u", i)))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    line(format!(
        "    return {};",
        join(
            inputs.chain(recurrent).chain(contact).chain(material),
            "\n        + "
        )
    ));
    line("}\n".into());

    line(format!(
        "fn output(o: u32, local: u32, {}) -> f32 {{",
        args(groups, "h")
    ));
    line(format!("    let i = W_OUT + o * {groups}u;"));
    let terms = (0..groups).map(|g| format!("dot(w4({}, local), h{g})", word("i", g)));
    line(format!("    return {};", join(terms, "\n        + ")));
    line("}\n".into());

    if shape.materials_io {
        line(format!(
            "fn material_output(o: u32, local: u32, {}) -> f32 {{",
            args(groups, "h")
        ));
        line(format!("    let i = M_OUT + o * {groups}u;"));
        let terms = (0..groups).map(|g| format!("dot(w4({}, local), h{g})", word("i", g)));
        line(format!("    return {};", join(terms, "\n        + ")));
        line("}\n".into());
    }

    line(format!(
        "fn adhesion_output(o: u32, local: u32, {}) -> f32 {{",
        args(groups, "h")
    ));
    line(format!("    let i = X_OUT + o * {groups}u;"));
    let terms = (0..groups).map(|g| format!("dot(w4({}, local), h{g})", word("i", g)));
    line(format!("    return {};", join(terms, "\n        + ")));
    line("}\n".into());

    line("struct Thought {".into());
    line("    h: Hidden,".into());
    line("    activity: f32,  // mean |dh|".into());
    for (i, what) in [
        "thrust, chemotaxis E, U, M0",
        "chemotaxis M3, M6, chirality, emit M0",
        "emit M1..M4",
        "emit M5..M7, division drive",
        "adhesion values 0..2, polarity bias",
    ]
    .into_iter()
    .enumerate()
    {
        line(format!("    y{i}: vec4<f32>,  // {what}"));
    }
    if shape.materials_io {
        line("    y5: vec4<f32>,  // exchange, craft, burn, slot".into());
    }
    line("}\n".into());

    line("fn think(x: Inputs, h: Hidden, local: u32) -> Thought {".into());
    (0..groups).for_each(|g| line(format!("    let r{g} = h.v{g} * GAIN_REC;")));
    for g in 0..groups {
        let sources = join(shape.sources(g).iter().map(|s| format!("r{s}")), ", ");
        let drives = (g * 4..g * 4 + 4)
            .map(|n| format!("        hidden_drive({n}u, local, x, {sources}),\n"));
        line(format!(
            "    let z{g} = act({open}w4({}, local) + vec4<f32>(\n{}    ){close});",
            word("B_H", g),
            join(drives, "")
        ));
    }
    for g in 0..groups {
        line(format!(
            "    let d{g} = (1.0 / (1.0 + exp(-{open}w4({}, local){close}))) * (z{g} - h.v{g});",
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
    for y in 0..RNN_OUTPUTS / 4 {
        let outputs =
            (y * 4..y * 4 + 4).map(|o| format!("        output({o}u, local, {state}),\n"));
        line(format!(
            "    t.y{y} = {open}w4({}, local) + vec4<f32>(\n{}    ){close};",
            word("B_OUT", y),
            join(outputs, "")
        ));
    }
    let outputs = (0..RNN_ADHESION_OUTPUTS)
        .map(|o| format!("        adhesion_output({o}u, local, {state}),\n"));
    line(format!(
        "    t.y{} = {open}w4(X_B, local) + vec4<f32>(\n{}    ){close};",
        RNN_OUTPUTS / 4,
        join(outputs, "")
    ));
    if shape.materials_io {
        let outputs = (0..RNN_MATERIAL_OUTPUTS)
            .map(|o| format!("        material_output({o}u, local, {state}),\n"));
        line(format!(
            "    t.y5 = {open}w4(M_B, local) + vec4<f32>(\n{}    ){close};",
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
        assert_eq!(RnnShape::new(8, 0).unwrap(), default);
        assert_eq!(
            (default.weight_words(), default.hidden_ext_words()),
            (129, 0)
        );
        assert_eq!(default.core_weight_words(), 104);
        for (hidden, fan_in) in [(32, 32), (40, 32), (64, 32)] {
            assert_eq!(RnnShape::new(hidden, 0).unwrap().fan_in(), fan_in);
        }
        let dense = RnnShape::new(64, 64).unwrap();
        assert_eq!(
            (
                dense.fan_in(),
                dense.core_weight_words(),
                dense.weight_words()
            ),
            (64, 1700, 1893)
        );
        assert_eq!(dense.hidden_ext_words(), 28);
        assert_eq!(RnnShape::new(64, 32).unwrap().core_weight_words(), 1188);
        let material = default.with_materials(true);
        assert_eq!(material.enzyme_word(), Some(129));
        assert_eq!(material.offsets().m_in, 130);
        assert_eq!(material.offsets().m_out, 146);
        assert_eq!(material.offsets().m_b, 154);
        assert_eq!(material.weight_words(), 155);
        for (hidden, fan_in) in [
            (0, 0),
            (4, 0),
            (12, 0),
            (264, 0),
            (16, 2),
            (16, 6),
            (16, 20),
        ] {
            assert!(RnnShape::new(hidden, fan_in).is_err(), "{hidden} {fan_in}");
        }
        // Genome words double as random streams in lifecycle_apply.wgsl and engine.rs, whose other
        // streams start at 0x1000; `weight_stream` moves larger genomes out of their way.
        assert!(dense.weight_words() <= 0x1000);
        let largest = RnnShape::new(MAX_RNN_HIDDEN, MAX_RNN_HIDDEN)
            .unwrap()
            .weight_words();
        assert!(largest > 0x1000 && largest < 0x8000_0000);
        assert_eq!(
            (weight_stream(0xfff), weight_stream(0x1000)),
            (0xfff, 0x8000_1000)
        );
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
        for (name, source) in [
            ("cell_sense_rnn.wgsl", SENSE),
            ("lifecycle_apply.wgsl", APPLY),
        ] {
            let generated = replace_rnn_block(name, source, RnnShape::default()).unwrap();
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
    fn material_regions_select_one_branch() {
        let source = "a\n  // BEGIN MATERIALS\nb\n  // ELSE MATERIALS\nc\n// END MATERIALS\nd\n// BEGIN MATERIALS\ne\n// END MATERIALS\n";
        assert_eq!(select_materials("x", source, true).unwrap(), "a\nb\nd\ne\n");
        assert_eq!(select_materials("x", source, false).unwrap(), "a\nc\nd\n");
        for bad in [
            "// BEGIN MATERIALS\n",
            "// ELSE MATERIALS\n",
            "// END MATERIALS\n",
            "// BEGIN MATERIALS\n// BEGIN MATERIALS\n// END MATERIALS\n",
        ] {
            assert!(select_materials("x", bad, true).is_err(), "{bad}");
        }
        let legacy = RnnShape::default().with_enzymes(true);
        assert_eq!(
            legacy.weight_words(),
            RnnShape::default().weight_words() + 1
        );
        assert_eq!(
            legacy.enzyme_word(),
            Some(RnnShape::default().weight_words())
        );
        let shape = RnnShape::default().with_materials(true);
        assert!(shape.materials_io());
        assert_eq!(RnnShape::default().enzyme_word(), None);

        let old_genome = vec![0x1234_5678; RnnShape::default().weight_words() as usize];
        let converted = RnnShape::default()
            .zero_pad_genome(shape, &old_genome)
            .unwrap();
        assert_eq!(&converted[..old_genome.len()], old_genome.as_slice());
        assert!(converted[old_genome.len()..].iter().all(|&word| word == 0));
        let legacy_genome = vec![0x8765_4321; legacy.weight_words() as usize];
        let converted = legacy.zero_pad_genome(shape, &legacy_genome).unwrap();
        assert_eq!(&converted[..legacy_genome.len()], legacy_genome.as_slice());
        assert!(
            converted[legacy_genome.len()..]
                .iter()
                .all(|&word| word == 0)
        );
    }

    #[test]
    fn every_size_generates_valid_wgsl() {
        for hidden in (8..=MAX_RNN_HIDDEN).step_by(8) {
            for (fan_in, materials) in [
                (4, false),
                (8, true),
                (hidden / 2, false),
                (hidden, hidden % 64 == 0),
            ] {
                let shape = RnnShape::new(hidden, fan_in)
                    .unwrap()
                    .with_materials(materials);
                for (name, source) in [
                    ("cell_sense_rnn.wgsl", SENSE),
                    ("lifecycle_apply.wgsl", APPLY),
                ] {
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
