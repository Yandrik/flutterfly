//! Native seam regression: translate the same committed fields by 8 fine units.
//! No cells move, no sources, no feedback. Tests actual GPU diffusion, not CPU modulo.
use super::*;

#[test]
fn coupled_ecology_shader_layouts_validate() {
    for hidden_size in [8,16,32] {
        let o=Opt{hidden_size,developmental_controller:1,developmental_lifecycle:1,
            cubic_sampling:1,independent_steering:1,neural_tanh:1,turnover_rate:0.012,
            sensor_frame:3,polar_signals:1,native_fields:1,donation:0,
            quorum_metabolism:1,corpse_field:1,bilateral_sensing:1,resource_thermostat:1,
            population_pi:1,quorum_eta_percent:140,..Opt::default()};
        for shader in [o.shader(),o.shader_with_shards(1024)] {
            let m=naga::front::wgsl::parse_str(&shader).expect("coupled WGSL parse");
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all()).validate(&m).expect("coupled WGSL validate");
        }
    }
}

#[test]
#[ignore = "requires a native GPU; run explicitly on each driver"]
fn native_periodic_seam() {
    let adapter_index=std::env::var("FLUTTER_TEST_ADAPTER").ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(0);
    for grid in [24u32,96,128] {
        let instance=wgpu::Instance::default();
        let adapters=instance.enumerate_adapters(wgpu::Backends::all());
        let adapter=adapters.get(adapter_index).expect("FLUTTER_TEST_ADAPTER out of range");
        eprintln!("seam probe G{grid}: {:?}",adapter.get_info());
        let o=Opt{grid,initial:1,cap:8,native_fields:1,medium_flow:1,supply:0,ambient:0,
            sensor_frame:3,polar_signals:1,hidden_size:8,donation:0,cic:1,cubic_sampling:1,
            developmental_controller:1,independent_steering:1,neural_tanh:1,..Opt::default()};
        let (mut cells,weights,_)=initial_state(&o);
        cells[0].x=0.25;cells[0].y=grid as f32-0.25;
        let mut shifted=cells.clone();shifted[0].x=8.25;shifted[0].y=7.75;
        let mut a=vec![Texel::zeroed();o.field_slots() as usize];
        let mut b=a.clone();
        let mut pairs=Vec::new();
        let mut offset=0usize;
        for stride in [1u32,2,8] {
            let g=grid/stride;
            for y in 0..g {for x in 0..g {
                let i=offset+(y*g+x) as usize;
                let j=offset+(((y+8/stride)%g)*g+(x+8/stride)%g) as usize;
                for c in 0..F {
                    let value=(hash32(i as u32*37+c as u32)%2001) as i32-1000;
                    a[i].v[c]=if c==0||c==1||c==15 {value.abs()} else {value};
                }
                b[j]=a[i];pairs.push((i,j));
            }}
            offset+=(g*g) as usize;
        }
        let gpu=Arc::new(Gpu::new(adapter,&o));
        let run=|field:&[Texel],state:&[Cell]| {
            let w=World::new(gpu.clone(),&o,"seam",state,&weights,field);
            let mut enc=gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("seam diffuse"),timestamp_writes:None});
                pass.set_pipeline(&gpu.pipelines[1]);pass.set_bind_group(0,&w.bind,&[]);
                pass.dispatch_workgroups((o.field_slots() as u32).div_ceil(WORKGROUP),1,1);
            }
            gpu.queue.submit(Some(enc.finish()));
            let diffuse=gpu.read(&w._mid,o.field_slots()*64);
            let mut enc=gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("seam cubic sensing"),timestamp_writes:None});
                pass.set_pipeline(&gpu.pipelines[4]);pass.set_bind_group(0,&w.bind,&[]);
                pass.dispatch_workgroups(o.cap.div_ceil(WORKGROUP),1,1);
            }
            gpu.queue.submit(Some(enc.finish()));
            let proposal=w.read_cells_canonical(&o);
            (diffuse,proposal)
        };
        let (aa,ac)=run(&a,&cells);let (bb,bc)=run(&b,&shifted);
        assert_eq!(&ac[8..CELL_CANONICAL_BYTES],&bc[8..CELL_CANONICAL_BYTES],"G{grid} translated cubic neural proposal");
        for (i,j) in pairs {
            assert_eq!(&aa[i*64..i*64+64],&bb[j*64..j*64+64],"G{grid} translated diffusion at {i}->{j}");
        }
    }
}
