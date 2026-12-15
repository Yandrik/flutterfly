//! Versioned bank records. One file contains independently replaceable cohort entries.
use super::*;
use serde_json::json;

pub(super) fn fingerprint(record: &[f32]) -> String {
    let mut hash = Fnv::new();
    for v in record {
        hash.add(&v.to_le_bytes());
    }
    format!("{:016x}", hash.0)
}

pub(super) fn initialize(o: &Opt, weights: &mut [f32]) -> Result<(), Box<dyn std::error::Error>> {
    let mut layout = json!({"format":"flutter-bank-1","hidden":o.hidden_size,"precision":"f32",
        "order":"Wi,Wh,bh,Wo,bo,affinity[3],density",
        "inputs":"3x16 fields,energy,velocity[2]","sensor_frame":o.sensor_frame,
        "outputs":"motor[2],uptake,birth,emissions[13] incl steering,reserve",
        "hash":"fnv1a64-le"});
    if o.developmental_controller==1 {
        layout["format"]=json!("flutter-bank-2");
        layout["order"]=json!("Wi,Wh,bh,Wo,bo,leak,Widentity,extra_outputs,identity_gain,identity_bias,traits");
        layout["outputs"]=json!("18 base,4 independent emissions,4 contour motors,16 identity drives");
    }
    let stride = o.genome_stride();
    if let Some(path) = &o.bank_input {
        let data: serde_json::Value = serde_json::from_reader(fs::File::open(path)?)?;
        if data["layout"] != layout {
            return Err("incompatible controller layout or sensor frame".into());
        }
        let entries = data["entries"].as_array().ok_or("missing entries")?;
        if entries.len() != o.genome_slots() as usize {
            return Err("expected one entry per cohort".into());
        }
        for (row, entry) in weights.chunks_exact_mut(stride).zip(entries) {
            let values: Vec<f32> = serde_json::from_value(entry["values"].clone())?;
            if values.len() != stride
                || values.iter().any(|v| !v.is_finite())
                || entry["hash"] != fingerprint(&values)
            {
                return Err("invalid bank length, nonfinite weight or hash mismatch".into());
            }
            row.copy_from_slice(&values);
        }
    }
    if let Some(path) = &o.bank_output {
        let entries: Vec<_> = weights
            .chunks_exact(stride)
            .map(|values| json!({"hash":fingerprint(values),"values":values}))
            .collect();
        let origin = if o.resume.is_some() {
            "checkpoint"
        } else if o.bank_input.is_some() {
            "import"
        } else {
            "hash32-v1"
        };
        let mut dest = std::io::BufWriter::new(fs::File::create_new(path)?);
        serde_json::to_writer(
            &mut dest,
            &json!({
                "layout":layout,"entries":entries,"initialization":origin,"seed":o.genome_seed.unwrap_or(o.seed),
                "sizes":o.cohort_sizes()
            }),
        )?;
        dest.flush()?;
    }
    Ok(())
}
