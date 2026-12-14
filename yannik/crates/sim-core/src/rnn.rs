//! Size and wiring of the shared developmental network, and the WGSL that is generated from it.
//!
//! Every cell in the world executes the same `RNN_INPUTS -> H leaky tanh -> RNN_OUTPUTS` network
//! with full-`f32` weights stored once in a read-only storage buffer (`world_weights`). Neurons
//! are handled four at a time ("groups"), matching `vec4<f32>` ALU lanes.
//!
//! Sizes are baked into the shaders. Networks up to `UNROLLED_MAX_HIDDEN` neurons are fully
//! unrolled, so hidden activations live in registers and every weight index is a compile-time
//! constant. Larger networks loop over groups instead: they read last tick's activations from
//! the `hidden_prev` snapshot and write the new ones straight into `hidden_ext`. Changing the
//! shape recompiles the pipelines and reallocates the weight and hidden-state buffers.

use anyhow::{Context, Result, ensure};

use crate::layout::{
    ADHESION_DIM, BEHAVIOR_OUTPUTS, CELL_HIDDEN, IDENTITY_DIM, RNN_INPUTS, RNN_OUTPUTS,
};

/// Largest supported network.
pub const MAX_RNN_HIDDEN: u32 = 4096;
/// Largest network that is compiled as fully unrolled code; larger ones use the looped shader.
pub const UNROLLED_MAX_HIDDEN: u32 = 64;
/// Buffers that the overflow activations of a looped network are spread over, so that no single
/// storage binding has to exceed the device limit (2 GiB on common drivers).
pub const HIDDEN_CHUNKS: usize = 8;
/// Default hidden neuron count for shared developmental DNA.
pub const DEFAULT_RNN_HIDDEN: u32 = 16;
/// Default fan-in; networks up to this size are fully connected.
const DEFAULT_FAN_IN: u32 = 32;

/// `vec4<f32>` row offsets of one shared genome, in order.
pub(crate) struct Offsets {
    pub(crate) w_rec: u32,
    pub(crate) b_h: u32,
    pub(crate) b_leak: u32,
    pub(crate) w_out: u32,
    pub(crate) b_out: u32,
    /// Identity-to-output gain map: `IDENTITY_DIM / 4` rows for each behaviour output.
    pub(crate) id_gain: u32,
    /// Identity-to-output bias map, same layout as `id_gain`.
    pub(crate) id_bias: u32,
    /// `ADHESION_DIM` rows of the identity adhesion matrix `A`.
    pub(crate) adhesion: u32,
    pub(crate) total: u32,
}

/// Validated, resolved network shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RnnShape {
    hidden: u32,
    fan_in: u32,
}

impl Default for RnnShape {
    /// Default developmental network shape: `RNN_INPUTS -> 16 (dense) -> RNN_OUTPUTS`.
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
        Ok(Self { hidden, fan_in })
    }

    pub fn hidden(self) -> u32 {
        self.hidden
    }

    pub fn fan_in(self) -> u32 {
        self.fan_in
    }

    /// Whether the network is too large to unroll and runs as loops over `hidden_prev`.
    pub fn looped(self) -> bool {
        self.hidden > UNROLLED_MAX_HIDDEN
    }

    /// Number of `vec4<f32>` entries in the shared `world_weights` buffer.
    pub fn weight_vec4s(self) -> u32 {
        self.offsets().total
    }

    /// Words per cell in the `hidden_ext` buffer: activations that do not fit into `Cell`.
    pub fn hidden_ext_words(self) -> u32 {
        (self.hidden - CELL_HIDDEN) / 2
    }

    /// Words per cell in each full `hidden_ext` chunk. Always even, so the two words of a group
    /// of four neurons share a chunk. Unrolled networks keep everything in the first chunk.
    pub fn chunk_words(self) -> u32 {
        let words = self.hidden_ext_words();
        if !self.looped() {
            return words;
        }
        let per_chunk = words.div_ceil(HIDDEN_CHUNKS as u32);
        per_chunk + per_chunk % 2
    }

    /// Number of `hidden_ext` chunks that hold activations.
    pub fn chunk_count(self) -> u32 {
        match self.hidden_ext_words() {
            0 => 0,
            words => words.div_ceil(self.chunk_words()),
        }
    }

    /// Words per cell stored in `chunk`.
    pub fn chunk_len(self, chunk: u32) -> u32 {
        let start = chunk * self.chunk_words();
        self.hidden_ext_words()
            .saturating_sub(start)
            .min(self.chunk_words())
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
        let id_gain = b_out + RNN_OUTPUTS / 4;
        let id_bias = id_gain + BEHAVIOR_OUTPUTS * (IDENTITY_DIM / 4);
        let adhesion = id_bias + BEHAVIOR_OUTPUTS * (IDENTITY_DIM / 4);
        Offsets {
            w_rec,
            b_h,
            b_leak,
            w_out,
            b_out,
            id_gain,
            id_bias,
            adhesion,
            total: adhesion + ADHESION_DIM,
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
    // Checkouts on Windows may turn the shaders' line endings into CRLF, which the markers would miss.
    let source = &source.replace("\r\n", "\n");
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
         const EXT_GROUPS: u32 = {}u;\n\n{}",
        shape.hidden_ext_words() / 2,
        ext_access(shape, false),
    )
}

/// WGSL accessors for the two packed words of one neuron group in the chunked `hidden_ext`
/// buffers (`ext_pair`, `set_ext_pair`) and, with `prev`, in the `hidden_prev` snapshot.
fn ext_access(shape: RnnShape, prev: bool) -> String {
    let chunks = shape.chunk_count().max(1);
    let buffer = |base: &str, chunk: u32| match chunk {
        0 => base.to_owned(),
        _ => format!("{base}{chunk}"),
    };
    let mut s = format!(
        "// Activations 8.. are spread over {chunks} buffer(s) of up to CHUNK_WORDS words per cell.\n\
         const CHUNK_WORDS: u32 = {}u;\n\n",
        shape.chunk_words().max(2)
    );
    let mut reader = |name: &str, base: &str| {
        s.push_str(&format!(
            "fn {name}(word: u32, slot: u32) -> vec2<u32> {{\n"
        ));
        s.push_str("    let i = (word % CHUNK_WORDS) * u.max_cells + slot;\n");
        s.push_str("    var pair: vec2<u32>;\n");
        if chunks > 1 {
            s.push_str("    switch (word / CHUNK_WORDS) {\n");
        }
        for chunk in 0..chunks {
            let b = buffer(base, chunk);
            let read = format!("pair = vec2<u32>({b}[i], {b}[i + u.max_cells]);");
            if chunks == 1 {
                s.push_str(&format!("    {read}\n"));
            } else if chunk + 1 == chunks {
                s.push_str(&format!("        default: {{ {read} }}\n"));
            } else {
                s.push_str(&format!("        case {chunk}u: {{ {read} }}\n"));
            }
        }
        if chunks > 1 {
            s.push_str("    }\n");
        }
        s.push_str("    return pair;\n}\n\n");
    };
    reader("ext_pair", "hidden_ext");
    if prev {
        reader("prev_pair", "hidden_prev");
    }
    s.push_str("fn set_ext_pair(word: u32, slot: u32, pair: vec2<u32>) {\n");
    s.push_str("    let i = (word % CHUNK_WORDS) * u.max_cells + slot;\n");
    if chunks > 1 {
        s.push_str("    switch (word / CHUNK_WORDS) {\n");
    }
    for chunk in 0..chunks {
        let b = buffer("hidden_ext", chunk);
        let write = format!("{b}[i] = pair.x; {b}[i + u.max_cells] = pair.y;");
        if chunks == 1 {
            s.push_str(&format!("    {write}\n"));
        } else if chunk + 1 == chunks {
            s.push_str(&format!("        default: {{ {write} }}\n"));
        } else {
            s.push_str(&format!("        case {chunk}u: {{ {write} }}\n"));
        }
    }
    if chunks > 1 {
        s.push_str("    }\n");
    }
    s.push_str("}\n");
    s
}

fn sense_block(shape: RnnShape) -> String {
    let hidden = shape.hidden;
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
        ("W_IN", 0),
        ("W_REC", at.w_rec),
        ("B_H", at.b_h),
        ("B_LEAK", at.b_leak),
        ("W_OUT", at.w_out),
        ("B_OUT", at.b_out),
        ("ID_GAIN", at.id_gain),
        ("ID_BIAS", at.id_bias),
        ("ADHESION", at.adhesion),
    ] {
        line(format!("const {name}: u32 = {value}u;"));
    }
    line(format!("const GAIN_REC: f32 = {:?};", gain(shape.fan_in)));
    line(format!("const GAIN_OUT: f32 = {:?};\n", gain(hidden)));

    line(format!("const GENOME_VEC4S: u32 = {}u;", at.total));
    line("// Where the current cell's genome starts in `world_weights`; set per cell.".into());
    line("var<private> genome_base: u32 = 0u;\n".into());
    line("fn w4(word: u32) -> vec4<f32> {".into());
    line("    return world_weights[genome_base + word];".into());
    line("}\n".into());

    line("struct Inputs {".into());
    let fields = join(
        (0..in_groups).map(|i| format!("{}: vec4<f32>", input_field(i))),
        ", ",
    );
    line(format!("    {fields},"));
    line("}\n".into());

    line(
        "// Result of one network step. `h0`/`h1` are the eight activations kept in `Cell`; the"
            .into(),
    );
    line("// others have already been written to `hidden_ext`.".into());
    line("struct Brain {".into());
    line("    h0: vec4<f32>,".into());
    line("    h1: vec4<f32>,".into());
    line("    activity: f32,  // mean |dh|".into());
    line("    bad: bool,      // some activation is not finite".into());
    for y in 0..out_groups {
        line(format!("    y{y}: vec4<f32>,"));
    }
    line("}\n".into());

    let body = if shape.looped() {
        looped_network(shape)
    } else {
        unrolled_network(shape)
    };
    s.push_str(&body);
    s
}

/// Loops over groups; old activations come from `Cell` (first two groups) and `hidden_prev`.
fn looped_network(shape: RnnShape) -> String {
    let (hidden, groups, taps) = (shape.hidden, shape.groups(), shape.taps());
    let in_groups = RNN_INPUTS / 4;
    let out_groups = RNN_OUTPUTS / 4;
    let cell_groups = CELL_HIDDEN / 4;
    let dense = taps == groups;

    let mut s = String::new();
    let mut line = |text: String| {
        s.push_str(&text);
        s.push('\n');
    };
    line(format!("const GROUPS: u32 = {groups}u;"));
    line(format!("const TAPS: u32 = {taps}u;\n"));
    line(ext_access(shape, true));

    line("// Last tick's activations of one group of four neurons.".into());
    line("fn old_group(g: u32, packed: vec4<u32>, slot: u32) -> vec4<f32> {".into());
    line("    if (g == 0u) {".into());
    line("        return vec4<f32>(unpack2x16snorm(packed.x), unpack2x16snorm(packed.y));".into());
    line("    }".into());
    line("    if (g == 1u) {".into());
    line("        return vec4<f32>(unpack2x16snorm(packed.z), unpack2x16snorm(packed.w));".into());
    line("    }".into());
    line(format!(
        "    let pair = prev_pair((g - {cell_groups}u) * 2u, slot);"
    ));
    line("    return vec4<f32>(unpack2x16snorm(pair.x), unpack2x16snorm(pair.y));".into());
    line("}\n".into());

    line("fn clear_hidden_ext(slot: u32) {".into());
    line(format!(
        "    for (var word = 0u; word < {}u; word += 2u) {{",
        shape.hidden_ext_words()
    ));
    line("        set_ext_pair(word, slot, vec2<u32>(0u));".into());
    line("    }".into());
    line("}\n".into());

    line("fn run_network(x: Inputs, packed: vec4<u32>, slot: u32) -> Brain {".into());
    let xs = join(
        (0..in_groups).map(|i| format!("x.{}", input_field(i))),
        ", ",
    );
    line(format!("    var xs = array<vec4<f32>, {in_groups}>({xs});"));
    if !dense {
        // Group distances each group listens to; identical for every group (ring wiring).
        let dist = join(shape.sources(0).iter().map(|d| format!("{d}u")), ", ");
        line(format!("    var dist = array<u32, {taps}>({dist});"));
    }
    line(format!("    var y: array<f32, {RNN_OUTPUTS}>;"));
    line("    var b: Brain;".into());
    line("    var activity = 0.0;".into());
    line("    var bad = false;".into());
    line("    for (var g = 0u; g < GROUPS; g++) {".into());
    line("        let n = g * 4u;".into());
    line("        var z = vec4<f32>(0.0);".into());
    line(format!(
        "        for (var i = 0u; i < {in_groups}u; i++) {{"
    ));
    line(format!("            let wi = W_IN + n * {in_groups}u + i;"));
    line("            let xi = xs[i];".into());
    line(format!(
        "            z += vec4<f32>(dot(w4(wi), xi), dot(w4(wi + {in_groups}u), xi), dot(w4(wi + {}u), xi), dot(w4(wi + {}u), xi));",
        in_groups * 2,
        in_groups * 3
    ));
    line("        }".into());
    line("        for (var t = 0u; t < TAPS; t++) {".into());
    if dense {
        line("            let r = old_group(t, packed, slot) * GAIN_REC;".into());
    } else {
        line(
            "            let r = old_group((g + dist[t]) % GROUPS, packed, slot) * GAIN_REC;"
                .into(),
        );
    }
    line("            let wr = W_REC + n * TAPS + t;".into());
    line(
        "            z += vec4<f32>(dot(w4(wr), r), dot(w4(wr + TAPS), r), dot(w4(wr + 2u * TAPS), r), dot(w4(wr + 3u * TAPS), r));"
            .into(),
    );
    line("        }".into());
    line("        let old = old_group(g, packed, slot);".into());
    line(
        "        let d = (1.0 / (1.0 + exp(-w4(B_LEAK + g)))) * (act(w4(B_H + g) + z) - old);"
            .into(),
    );
    line("        let h = old + d;".into());
    line("        activity += dot(abs(d), vec4<f32>(1.0));".into());
    line("        bad = bad || non_finite4(h);".into());
    line("        if (g == 0u) {".into());
    line("            b.h0 = h;".into());
    line("        } else if (g == 1u) {".into());
    line("            b.h1 = h;".into());
    line("        } else {".into());
    line(format!(
        "            set_ext_pair((g - {cell_groups}u) * 2u, slot, vec2<u32>(pack2x16snorm(h.xy), pack2x16snorm(h.zw)));"
    ));
    line("        }".into());
    line("        let hs = h * GAIN_OUT;".into());
    line(format!(
        "        for (var o = 0u; o < {RNN_OUTPUTS}u; o++) {{"
    ));
    line("            y[o] += dot(w4(W_OUT + o * GROUPS + g), hs);".into());
    line("        }".into());
    line("    }".into());
    line(format!(
        "    b.activity = activity * {:?};",
        1.0 / hidden as f32
    ));
    line("    b.bad = bad;".into());
    for o in 0..out_groups {
        let lanes = join((o * 4..o * 4 + 4).map(|i| format!("y[{i}]")), ", ");
        let word = match o {
            0 => "B_OUT".to_owned(),
            _ => format!("B_OUT + {o}u"),
        };
        line(format!("    b.y{o} = w4({word}) + vec4<f32>({lanes});"));
    }
    line("    return b;\n}".into());
    s
}

fn unrolled_network(shape: RnnShape) -> String {
    let (hidden, groups, taps) = (shape.hidden, shape.groups(), shape.taps());
    let in_groups = RNN_INPUTS / 4;
    let out_groups = RNN_OUTPUTS / 4;
    let mut s = String::new();
    let mut line = |text: String| {
        s.push_str(&text);
        s.push('\n');
    };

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

    line(format!(
        "fn output(o: u32, {}) -> f32 {{",
        args(groups, "h")
    ));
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
        let drives =
            (g * 4..g * 4 + 4).map(|n| format!("        hidden_drive({n}u, x, {sources}),\n"));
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
    line("    return t;\n}\n".into());

    line("fn clear_hidden_ext(slot: u32) {".into());
    line("    _ = store_hidden(Hidden(), slot);".into());
    line("}\n".into());

    line("fn run_network(x: Inputs, packed: vec4<u32>, slot: u32) -> Brain {".into());
    line("    let t = think(x, load_hidden(packed, slot));".into());
    line("    _ = store_hidden(t.h, slot);".into());
    line("    var b: Brain;".into());
    line("    b.h0 = t.h.v0;".into());
    line("    b.h1 = t.h.v1;".into());
    line("    b.activity = t.activity;".into());
    line("    b.bad = non_finite_hidden(t.h);".into());
    for y in 0..out_groups {
        line(format!("    b.y{y} = t.y{y};"));
    }
    line("    return b;\n}".into());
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
        assert_eq!(
            (default.weight_vec4s(), default.hidden_ext_words()),
            (662, 4)
        );
        assert_eq!(RnnShape::new(8, 0).unwrap().weight_vec4s(), 418);
        for (hidden, fan_in) in [(32, 32), (40, 32), (64, 32)] {
            assert_eq!(RnnShape::new(hidden, 0).unwrap().fan_in(), fan_in);
        }
        let dense = RnnShape::new(64, 64).unwrap();
        assert_eq!((dense.fan_in(), dense.weight_vec4s()), (64, 2798));
        assert_eq!(dense.hidden_ext_words(), 28);
        assert_eq!(RnnShape::new(64, 32).unwrap().weight_vec4s(), 2286);
        let big = RnnShape::new(MAX_RNN_HIDDEN, 0).unwrap();
        assert_eq!((big.fan_in(), big.hidden_ext_words()), (32, 2044));
        assert!(big.looped() && !dense.looped());
        assert_eq!(
            (big.chunk_words(), big.chunk_count(), big.chunk_len(7)),
            (256, 8, 252)
        );
        assert_eq!((dense.chunk_words(), dense.chunk_count()), (28, 1));
        assert_eq!(RnnShape::new(8, 0).unwrap().chunk_count(), 0);
        for hidden in (72..=MAX_RNN_HIDDEN).step_by(8) {
            let shape = RnnShape::new(hidden, 0).unwrap();
            let total: u32 = (0..shape.chunk_count()).map(|c| shape.chunk_len(c)).sum();
            assert_eq!(total, shape.hidden_ext_words());
            assert!(shape.chunk_count() as usize <= HIDDEN_CHUNKS && shape.chunk_words() % 2 == 0);
        }
        for (hidden, fan_in) in [
            (0, 0),
            (4, 0),
            (12, 0),
            (4104, 0),
            (16, 2),
            (16, 6),
            (16, 20),
        ] {
            assert!(RnnShape::new(hidden, fan_in).is_err(), "{hidden} {fan_in}");
        }
    }

    #[test]
    fn sparse_wiring_is_distinct_and_reaches_every_neuron() {
        let small = (8..=UNROLLED_MAX_HIDDEN)
            .step_by(8)
            .flat_map(|hidden| (8..=hidden).step_by(4).map(move |fan_in| (hidden, fan_in)));
        let large = [
            (136, 8),
            (256, 32),
            (1000, 32),
            (1024, 64),
            (4096, 8),
            (4096, 32),
        ];
        for (hidden, fan_in) in small.chain(large) {
            {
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
        let sizes =
            (8..=UNROLLED_MAX_HIDDEN + 16)
                .step_by(8)
                .chain([128, 256, 1000, 2048, MAX_RNN_HIDDEN]);
        for hidden in sizes {
            for fan_in in [4, 8, hidden / 2, hidden] {
                let shape = RnnShape::new(hidden, fan_in).unwrap();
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
