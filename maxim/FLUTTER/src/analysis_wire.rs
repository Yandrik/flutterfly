//! FLA1 analytical observation transport. Not a checkpoint or a physics layout.
use super::{Frame, H, O};
use serde_json::json;

// Four coordinates, eight u32 metadata values, two polarity components,
// O action values and H hidden values. All little endian, no padding.
const POINT_BYTES: usize = 56 + 2 * (O + H);
const _: () = assert!(POINT_BYTES == 220);

pub(super) fn encode(frame: &Frame<'_>) -> Vec<u8> {
    let worlds: Vec<_> = frame.worlds.iter().map(|w| json!({
        "name": &w.name, "adapter": &w.adapter, "population": w.population,
        "total_energy": w.total_energy, "field_energy": w.field_energy, "food_energy":w.food_energy,"kills":w.kills,"grazes":w.grazes,
        "generations": w.generations, "lineages": w.lineages,
        "births": w.births, "deaths": w.deaths, "immigrants": w.immigrants,
        "immigration_energy": w.immigration_energy, "mean_age": w.mean_age,
        "mean_generation": w.mean_generation, "state_hash": &w.state_hash,
        "reserve_energy": w.reserve_energy, "corpse_units":w.corpse_units, "reserve_kind":w.reserve_kind,
    })).collect();
    let metadata = serde_json::to_vec(&json!({
        "founding_bank_hashes": frame.founding_bank_hashes, "model": frame.model,
        "tick": frame.tick, "grid": frame.grid, "seed": frame.seed,
        "elapsed_seconds": frame.elapsed_seconds, "wall_ticks_per_second": frame.wall_ticks_per_second,
        "control_matches_twin": frame.control_matches_twin,
        "genomes_match_at_final": frame.genomes_match_at_final,
        "final_genome_hash": frame.final_genome_hash,
        "density_distance": frame.density_distance, "resource_distance": frame.resource_distance,
        "intervention": frame.intervention, "trace": frame.trace, "worlds": worlds,
    })).expect("analytical metadata");
    let field_count = frame.grid as usize * frame.grid as usize;
    let header = (8 + metadata.len() + 3) & !3;
    let length = header + frame.worlds.iter().map(|w| w.points.len()*POINT_BYTES + field_count*64).sum::<usize>();
    let mut bytes = Vec::with_capacity(length);
    bytes.extend_from_slice(b"FLA1");
    bytes.extend_from_slice(&(u32::try_from(metadata.len()).expect("metadata length")).to_le_bytes());
    bytes.extend_from_slice(&metadata);
    bytes.resize(header, 0);
    for w in frame.worlds {
        assert_eq!(w.population,w.points.len());
        for p in &w.points {
            for x in [p.x,p.y,p.vx,p.vy] { bytes.extend_from_slice(&x.to_le_bytes()); }
            for x in [p.energy,p.founder,p.cohort.unwrap_or(u32::MAX),p.genome_index,p.slot,p.born,p.age,p.generation] {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            for x in p.polarity { bytes.extend_from_slice(&x.to_le_bytes()); }
            for x in p.actions.iter().chain(p.hidden.iter()) { bytes.extend_from_slice(&x.to_le_bytes()); }
        }
        for plane in [&w.density,&w.resources,&w.reserve] {
            assert_eq!(plane.len(),field_count);
            #[cfg(target_endian="little")]
            bytes.extend_from_slice(bytemuck::cast_slice(plane));
            #[cfg(target_endian="big")]
            for x in plane { bytes.extend_from_slice(&x.to_le_bytes()); }
        }
        assert_eq!(w.signals.len(),13);
        for plane in &w.signals {
            assert_eq!(plane.len(),field_count);
            #[cfg(target_endian="little")]
            bytes.extend_from_slice(bytemuck::cast_slice(plane));
            #[cfg(target_endian="big")]
            for x in plane { bytes.extend_from_slice(&x.to_le_bytes()); }
        }
    }
    assert_eq!(bytes.len(),length);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Point, Snapshot, Intervention, Trace};
    #[test]
    fn analysis_wire_matches_json_metadata_and_values() {
        let point = Point {x: 1.25,y: -0.5,vx: 0.125,vy: -0.25,energy: 123,founder: 44,
            cohort: None,genome_index: 8,slot: 7,born: 9,age: 10,generation: 11,polarity: [0.5,-0.5],actions: [-123;O],hidden:[456;H]};
        let snapshot = Snapshot{name:"A".into(),adapter:"fixture".into(),population:1,total_energy:123,field_energy:5,food_energy:0,kills:0,grazes:0,
            generations:11,lineages:1,lineage_metrics:None,births:12,deaths:3,immigrants:0,immigration_energy:0,mean_age:10.,mean_generation:11.,state_hash:"abc".into(),
            points:vec![point],density:vec![1,0,0,0],resources:vec![5,0,0,0],reserve:vec![7,0,0,0],reserve_energy:7,corpse_units:0,reserve_kind:"energy",
            signals:(0..13).map(|i|vec![-i,0,0,0]).collect(),cell_bytes:vec![],field_bytes:vec![]};
        let intervention=Intervention{scope:"cell",bank_changes:vec![],kind:"none".into(),slot:0,requested_delta:0.,before:0.,after:0.,before_bits:"".into(),after_bits:"".into(),scheduled_tick:0,applied_tick:None,weight_index:0,resolved_weight_index:0,target_born:None,status:"none"};
        let trace=Trace::default();let snapshots=[snapshot];
        let frame=Frame{founding_bank_hashes:&[],model:"fixture",tick:5,grid:2,seed:42,elapsed_seconds:1.,wall_ticks_per_second:5.,control_matches_twin:None,genomes_match_at_final:None,final_genome_hash:None,density_distance:None,resource_distance:None,intervention:&intervention,trace:&trace,worlds:&snapshots};
        let bytes=encode(&frame);assert_eq!(&bytes[..4],b"FLA1");
        let n=u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let actual:serde_json::Value=serde_json::from_slice(&bytes[8..8+n]).unwrap();
        let mut expected=serde_json::to_value(&frame).unwrap();
        for k in ["points","density","resources","reserve","signals"] {expected["worlds"][0].as_object_mut().unwrap().remove(k);}
        assert_eq!(actual,expected);
        let at=(8+n+3)&!3;let p=&bytes[at..at+220];
        assert_eq!(&p[0..4],&1.25f32.to_le_bytes());assert_eq!(&p[24..28],&u32::MAX.to_le_bytes());
        assert_eq!(&p[56..58],&(-123i16).to_le_bytes());assert_eq!(&p[92..94],&456i16.to_le_bytes());
        let fields=&bytes[at+220..];assert_eq!(fields.len(),256);assert_eq!(&fields[16..20],&5u32.to_le_bytes());assert_eq!(&fields[64..68],&(-1i32).to_le_bytes());
    }
}
