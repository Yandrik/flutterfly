const RUNTIME_FIELDS: u32 = 0u;
const EMISSION_UNITS: u32 = 32u;
const EMISSION_COST_DIVISOR: u32 = 8u;
const RELATIVE_SENSING: u32 = 0u;
const EFFORT_METABOLISM: u32 = 0u;
const INITIAL_WEIGHT_PERCENT: u32 = 100u;
const FLOW_RELAX_PERCENT: u32 = 0u;
const ENERGY_GATED_TURNOVER: u32 = 0u;
const DIVISION_THRESHOLD: u32 = 4096u;
const COARSE_DIFFUSION_DIVISOR: u32 = 0u;
const NUTRIENT_DIFFUSION_DIVISOR: u32 = 16u;
const DEV_LIFECYCLE: u32 = 0u;
const QUORUM_METABOLISM: u32 = 0u;
const CORPSE_FIELD: u32 = 0u;
const BILATERAL_SENSING: u32 = 0u;
const RESOURCE_THERMOSTAT: u32 = 0u;
const POPULATION_PI: u32 = 0u;
const QUORUM_ETA_PERCENT: u32 = 100u;

const DEV_CONTROLLER: u32 = 0u;
const IDENTITY_ENABLED: u32 = 1u;
const CUBIC_SAMPLING: u32 = 0u;
const INDEPENDENT_STEERING: u32 = 0u;
const NEURAL_TANH: u32 = 0u;
const TURNOVER_RATE: f32 = 0.0;
const TURNOVER_TARGET: u32 = 56u;
const MEDIUM_LIFETIME: u32 = 0u;
const LONG_LIFETIME: u32 = 0u;
// NPF-WGPU-6: independent neural particle field prototype. See README for deviations.
const F: u32 = 16u;
const MEDIUM_FLOW: u32 = 0u;
const DAUGHTER_NOISE: i32 = -1;
const H: u32 = 64u;
const I: u32 = 51u;
const O: u32 = 18u;
const P: u32 = 8594u;
const GENE_STRIDE: u32 = P+4u;
const WEIGHT_SHARD_FLOATS: u32 = 0u;
const NONE: u32 = 0xffffffffu;
const ECAP: i32 = 4096;
struct Params { grid: u32, cap: u32, tick: u32, seed: u32, supply: u32, basal: u32, move_cost: u32, crowd: u32, max_age: u32, mutation_rate: f32, mutation_step: f32, signal_decay: u32, resource_mode: u32, donation: u32, uptake: u32, signal_diff: u32, pressure: u32, affinity: u32, chemotaxis: u32, reach: u32, source_period: u32, source_radius: u32, reserve_diff: u32, reserve_decay: u32, morphogen_scale: u32, sensor_frame: u32, brain_period: u32, memory_percent: u32, birth_density: u32, controller_mode: u32, pulse_period: u32, signal_cost: u32, cic: u32, ambient: u32, immigration_period: u32, smooth_transport: u32, directional_signals: u32, niche_strength: u32, chemistry_strength: u32, age_cost: u32, division_cost: u32, trait_mutation: f32, polar_signals: u32, alignment_strength: u32, polar_turn: u32, polar_decay: u32, native_fields: u32, resource_decay: u32, source_count: u32, field_mask: u32 }
struct Cell {
    x: f32, y: f32, vx: f32, vy: f32,
    energy: u32, alive: u32, founder: u32, born: u32,
    generation: u32, age: u32, demand: u32, immigrants: u32,
    h: array<f32,64>, a: array<f32,18>, births: u32, deaths: u32,
    polarity_x:f32, polarity_y:f32,
}
struct Texel { v: array<i32,16> }
struct Accum {
    demand: atomic<u32>, used: atomic<u32>, density: atomic<u32>, recycle: atomic<u32>,
    signal: array<atomic<i32>,13>, reserve_demand: atomic<u32>, reserve_used: atomic<u32>, reserve_gift: atomic<u32>,
}
struct Birth { winner: atomic<u32>, target_slot: u32 }
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage,read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage,read_write> weights0: array<f32>;
@group(0) @binding(3) var<storage,read_write> weights1: array<f32>;
@group(0) @binding(4) var<storage,read_write> old_field: array<Texel>;
@group(0) @binding(5) var<storage,read_write> mid_field: array<Texel>;
@group(0) @binding(6) var<storage,read_write> acc: array<Accum>;
@group(0) @binding(7) var<storage,read_write> birth: array<Birth>;
// GENOME_ACCESSORS
fn hash32(v: u32) -> u32 {
    var x = v; x = (x ^ (x >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu; return x ^ (x >> 16u);
}
fn rand01(v: u32) -> f32 { return f32(hash32(v) >> 8u) * (1.0/16777216.0); }
// BEGIN_PERIODIC_COORD
// Use only nonnegative unsigned remainder, even for i32::MIN. This avoids
// the signed-remainder seam failure documented in docs/MEDIUM_FLOW.md.
fn periodic_coord(v:i32,g:u32)->u32 {
    if v>=0 {return u32(v)%g;}
    let rem=(0u-bitcast<u32>(v))%g;
    return select(g-rem,0u,rem==0u);
}
// END_PERIODIC_COORD
fn wrap_index(x: i32, y: i32) -> u32 {
    return periodic_coord(y,cfg.grid)*cfg.grid+periodic_coord(x,cfg.grid);
}
fn wrap_pos(v: f32) -> f32 { let g = f32(cfg.grid); let q=v-floor(v/g)*g; return select(q,0.0,q>=g); }
fn bin_at(x: f32,y: f32) -> u32 { return wrap_index(i32(floor(x)),i32(floor(y))); }
// Four-point continuous coupling with integer, order-independent accumulation.
// Prefix partition sums exactly to the requested amount, including on torus seams.
struct Footprint { ids: vec4<u32>, cuts: vec4<u32> }
fn footprint(pos: vec2<f32>) -> Footprint {
    let p=floor(pos);let q=fract(pos);let x=i32(p.x);let y=i32(p.y);
    let a=u32(clamp((1.0-q.x)*(1.0-q.y)*256.0,0.0,256.0));
    let b=u32(clamp(q.x*(1.0-q.y)*256.0,0.0,f32(256u-a)));
    let c=u32(clamp((1.0-q.x)*q.y*256.0,0.0,f32(256u-a-b)));
    if cfg.cic==0u {return Footprint(vec4<u32>(wrap_index(x,y),wrap_index(x,y),wrap_index(x,y),wrap_index(x,y)),vec4<u32>(256u,256u,256u,256u));}
    return Footprint(vec4<u32>(wrap_index(x,y),wrap_index(x+1,y),wrap_index(x,y+1),wrap_index(x+1,y+1)),vec4<u32>(a,a+b,a+b+c,256u));
}
fn portion(amount:u32, fp:Footprint, k:u32) -> u32 {
    var lo=0u;if k>0u {lo=fp.cuts[k-1u];}
    return amount*fp.cuts[k]/256u-amount*lo/256u;
}
fn signed_portion(amount:i32, fp:Footprint,k:u32) -> i32 {
    let magnitude=i32(portion(u32(abs(amount)),fp,k));return select(-magnitude,magnitude,amount>=0);
}
// Bit 0 nutrient, 1 density interactions, 2..14 chemical lanes, 15 reserve/corpses, 16 momentum.
// Headless and archived runs compile the mask checks away.
fn field_enabled(c:u32)->bool {return RUNTIME_FIELDS==0u || (cfg.field_mask & (1u<<c))!=0u;}
fn density_units() -> u32 {return select(1u,256u,cfg.cic==1u);}
fn local_density(pos:vec2<f32>) -> f32 {
    if !field_enabled(1u) {return 0.0;}
    if cfg.cic==0u {return f32(max(0,mid_field[bin_at(pos.x,pos.y)].v[1]));}
    let p=floor(pos);let q=fract(pos);let x=i32(p.x);let y=i32(p.y);
    let a=f32(mid_field[wrap_index(x,y)].v[1]);let b=f32(mid_field[wrap_index(x+1,y)].v[1]);
    let c=f32(mid_field[wrap_index(x,y+1)].v[1]);let d=f32(mid_field[wrap_index(x+1,y+1)].v[1]);
    return mix(mix(a,b,q.x),mix(c,d,q.x),q.y)/256.0;
}
fn recycle_energy(amount:u32,fp:Footprint) {
    if !field_enabled(0u) {return;}
    for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){atomicAdd(&acc[fp.ids[k]].recycle,portion(amount,fp,k));}
}
// Corpses reuse the mutually exclusive donation plane (v[15], reserve_gift).
// Mass is a chemical concentration proxy, not stored nutrient energy.
fn deposit_corpse(fp:Footprint) {
    if CORPSE_FIELD==1u && field_enabled(15u) {
        for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++) {
            atomicAdd(&acc[fp.ids[k]].reserve_gift,portion(1843u,fp,k));
        }
    }
}
// ECOLOGY_FUNCTIONS
fn norm_field(v: i32, c: u32) -> f32 {
    if c == 0u || c == 15u { return f32(v)/4096.0; }
    if c == 1u { return min(f32(v)/(8.0*f32(density_units())), 1.0); }
    return clamp(f32(v)/512.0,-1.0,1.0);
}
fn sample_field(pos: vec2<f32>, c: u32) -> f32 {
    if !field_enabled(c) {return 0.0;}
    if CUBIC_SAMPLING==1u {return cubic_sample(pos,c).x;}
    let stride=signal_stride(c);let qpos=pos/f32(stride);let p=floor(qpos);let q=fract(qpos);let x=i32(p.x);let y=i32(p.y);
    let a=native_value(x,y,c,stride);let b=native_value(x+1,y,c,stride);
    let d=native_value(x,y+1,c,stride);let e=native_value(x+1,y+1,c,stride);
    return mix(mix(a,b,q.x),mix(d,e,q.x),q.y);
}
// Optional directional field: channels 13 and 14 (signal 12/13) encode a vector.
fn is_polar_channel(c:u32)->bool {return cfg.polar_signals==1u && (c==13u || c==14u);}
// Native coarse signal storage: independent medium and long grids appended to fine storage.
// Coarse texels hold integrated signed signal mass, not concentration.
fn signal_stride(c:u32)->u32 {
    if cfg.native_fields==1u && c>=6u && c<=14u && !is_polar_channel(c) {
        return select(8u,2u,c<=10u);
    }return 1u;
}
fn level_offset(stride:u32)->u32 {
    let fine=cfg.grid*cfg.grid;
    if stride==2u {return fine;}if stride==8u {return fine+fine/4u;}return 0u;
}
fn level_index(x:i32,y:i32,stride:u32)->u32 {
    let g=cfg.grid/stride;
    return level_offset(stride)+periodic_coord(y,g)*g+periodic_coord(x,g);
}
fn field_slots()->u32 {let fine=cfg.grid*cfg.grid;return fine+select(0u,fine/4u+fine/64u,cfg.native_fields==1u);}
fn level_footprint(pos:vec2<f32>,stride:u32)->Footprint {
    if stride==1u {return footprint(pos);}
    let qpos=pos/f32(stride);let base=floor(qpos);let q=fract(qpos);let x=i32(base.x);let y=i32(base.y);
    let a=u32(clamp((1.0-q.x)*(1.0-q.y)*256.0,0.0,256.0));
    let b=u32(clamp(q.x*(1.0-q.y)*256.0,0.0,f32(256u-a)));
    let c=u32(clamp((1.0-q.x)*q.y*256.0,0.0,f32(256u-a-b)));
    if cfg.cic==0u {return Footprint(vec4<u32>(level_index(x,y,stride)),vec4<u32>(256u));}
    return Footprint(vec4<u32>(level_index(x,y,stride),level_index(x+1,y,stride),level_index(x,y+1,stride),level_index(x+1,y+1,stride)),vec4<u32>(a,a+b,a+b+c,256u));
}
fn native_value(x:i32,y:i32,c:u32,stride:u32)->f32 {
    if stride==1u {return norm_field(mid_field[wrap_index(x,y)].v[c],c);}
    return clamp(f32(mid_field[level_index(x,y,stride)].v[c])/(512.0*f32(stride*stride)),-1.0,1.0);
}
fn native_location(j:u32)->vec3<u32> {
    let stride=select(8u,2u,j<level_offset(8u));let g=cfg.grid/stride;let id=j-level_offset(stride);
    return vec3<u32>(id%g,id/g,stride);
}
// Medium lanes 1..3 contain density and signed velocity sums. Transport
// uses integer periodic edge flux, then loses 1/8 (away from zero).
fn carry_medium(j:u32,x:u32,y:u32,c:u32)->i32 {
    // Keep both operands nonnegative even at the seam. Negative remainder
    // in the signed index path gave incorrect neighbors on a 12-wide level.
    let g=cfg.grid/2u;
    let row=level_offset(2u)+y*g;
    let col=level_offset(2u)+x;
    let west=row+(x+g-1u)%g;
    let east=row+(x+1u)%g;
    let north=col+((y+g-1u)%g)*g;
    let south=col+((y+1u)%g)*g;
    let v=old_field[j].v[c];
    let z=v-4*(v/16)+old_field[west].v[c]/16+old_field[east].v[c]/16
        +old_field[north].v[c]/16+old_field[south].v[c]/16;
    let loss=(abs(z)+7)/8;
    return z-select(-loss,loss,z>=0);
}
fn native_diffuse(j:u32) {
    let loc=native_location(j);let x=i32(loc.x);let y=i32(loc.y);let stride=loc.z;
    if stride==2u && cfg.sensor_frame==3u {
        if MEDIUM_FLOW>0u {
            mid_field[j].v[1]=carry_medium(j,loc.x,loc.y,1u);
            if MEDIUM_FLOW==2u {
                if field_enabled(16u) {
                    mid_field[j].v[2]=carry_medium(j,loc.x,loc.y,2u);
                    mid_field[j].v[3]=carry_medium(j,loc.x,loc.y,3u);
                }else{mid_field[j].v[2]=0;mid_field[j].v[3]=0;}
            }
        } else {
            let fx=x*2;let fy=y*2;
            mid_field[j].v[1]=old_field[wrap_index(fx,fy)].v[1]+old_field[wrap_index(fx+1,fy)].v[1]+old_field[wrap_index(fx,fy+1)].v[1]+old_field[wrap_index(fx+1,fy+1)].v[1];
        }
    }
    let n=level_index(x,y-1,stride);let s=level_index(x,y+1,stride);let w=level_index(x-1,y,stride);let e=level_index(x+1,y,stride);
    for(var c=6u;c<=14u;c++){
        if signal_stride(c)!=stride {continue;}
        if !field_enabled(c) {mid_field[j].v[c]=0;continue;}
        let v=old_field[j].v[c];let k=select(max(8,i32(cfg.signal_diff)),i32(COARSE_DIFFUSION_DIVISOR),COARSE_DIFFUSION_DIVISOR>0u);
        let z=v-4*(v/k)+old_field[n].v[c]/k+old_field[s].v[c]/k+old_field[w].v[c]/k+old_field[e].v[c]/k;
        let derived=cfg.signal_decay*select(8u,3u,stride==2u);let custom_lifetime=select(LONG_LIFETIME,MEDIUM_LIFETIME,stride==2u);let lifetime=i32(select(derived,custom_lifetime,custom_lifetime>0u));
        let loss=(abs(z)+lifetime-1)/lifetime;
        mid_field[j].v[c]=z-select(-loss,loss,z>=0);
    }
}
fn unit_or(v:vec2<f32>,fallback:vec2<f32>)->vec2<f32> {
    if dot(v,v)>0.000001 {return normalize(v);}return fallback;
}
fn polar_axis(j:u32)->vec2<f32> {return unit_or(vec2<f32>(cells[j].polarity_x,cells[j].polarity_y),vec2<f32>(1.0,0.0));}
// Keep the vector direction intact at high concentrations: unlike scalar RNN
// observations, this pair is not independently clamped before normalization.
fn polar_texel(id:u32)->vec2<f32> {return vec2<f32>(f32(mid_field[id].v[13]),f32(mid_field[id].v[14]))/512.0;}
// Interpolate momentum and mass together before normalizing. The floor
// reduces the influence of vanishing traces. No passive velocity force.
fn sample_flow(pos:vec2<f32>)->vec2<f32> {
    if !field_enabled(16u) {return vec2<f32>(0.0);}
    let fp=level_footprint(pos,2u);
    var flow=vec3<f32>(0.0);
    for(var k=0u;k<4u;k++){
        let j=fp.ids[k];
        let weight=f32(portion(256u,fp,k))/256.0;
        flow+=weight*vec3<f32>(f32(mid_field[j].v[2]),f32(mid_field[j].v[3]),f32(mid_field[j].v[1]));
    }
    return flow.xy/max(2048.0,flow.z);
}
// Shared momentum relaxes the sensing axis, not the physical velocity.
// This is an optional analogue of peer flow alignment, not an attraction force.
fn sensing_axis(j:u32,pos:vec2<f32>)->vec2<f32> {
    let axis=polar_axis(j);
    if FLOW_RELAX_PERCENT>0u && MEDIUM_FLOW==2u {
        let flow=sample_flow(pos);
        if dot(flow,flow)>0.000001 {
            let t=f32(FLOW_RELAX_PERCENT)*0.01;
            return unit_or(axis*(1.0-t)+normalize(flow)*t,axis);
        }
    }
    return axis;
}
fn sample_polar(pos:vec2<f32>)->vec2<f32> {
    if !field_enabled(13u)||!field_enabled(14u){return vec2<f32>(0.0);}
    let p=floor(pos);let q=fract(pos);let x=i32(p.x);let y=i32(p.y);
    let a=polar_texel(wrap_index(x,y));let b=polar_texel(wrap_index(x+1,y));
    let d=polar_texel(wrap_index(x,y+1));let e=polar_texel(wrap_index(x+1,y+1));
    return (a*(1.0-q.x)+b*q.x)*(1.0-q.y)+(d*(1.0-q.x)+e*q.x)*q.y;
}
// Value and exact within-texel derivative of bilinear interpolation, four fetches.
// Tensor cubic B-spline, as in both Yannik samplers; FLUTTER native storage and normalization retained.
fn cubic_weights(t:f32)->vec4<f32>{let u=1.0-t;return vec4<f32>(u*u*u,3.0*t*t*t-6.0*t*t+4.0,-3.0*t*t*t+3.0*t*t+3.0*t+1.0,t*t*t)/6.0;}
fn cubic_derivative(t:f32)->vec4<f32>{let u=1.0-t;return vec4<f32>(-0.5*u*u,1.5*t*t-2.0*t,-1.5*t*t+t+0.5,0.5*t*t);}
fn cubic_sample(pos:vec2<f32>,c:u32)->vec3<f32>{
    let stride=signal_stride(c);let q=pos/f32(stride);let p=vec2<i32>(floor(q));let f=fract(q);
    let wx=cubic_weights(f.x);let wy=cubic_weights(f.y);let dx=cubic_derivative(f.x);let dy=cubic_derivative(f.y);
    var result=vec3<f32>(0.0);
    for(var y=0u;y<4u;y++){for(var x=0u;x<4u;x++){
        let v=native_value(p.x+i32(x)-1,p.y+i32(y)-1,c,stride);
        result+=v*vec3<f32>(wx[x]*wy[y],dx[x]*wy[y],wx[x]*dy[y]);
    }}return vec3<f32>(result.x,result.yz/f32(stride));
}
fn sample_gradient(pos:vec2<f32>,c:u32)->vec3<f32> {
    if !field_enabled(c) {return vec3<f32>(0.0);}
    if CUBIC_SAMPLING==1u {return cubic_sample(pos,c);}
    let stride=signal_stride(c);let qpos=pos/f32(stride);let p=floor(qpos);let q=fract(qpos);let x=i32(p.x);let y=i32(p.y);
    let a=native_value(x,y,c,stride);let b=native_value(x+1,y,c,stride);
    let d=native_value(x,y+1,c,stride);let e=native_value(x+1,y+1,c,stride);
    return vec3<f32>(mix(mix(a,b,q.x),mix(d,e,q.x),q.y),mix(b-a,e-d,q.y)/f32(stride),mix(d-a,e-b,q.x)/f32(stride));
}
// Symmetric field gradients; local pressure and longer-range signed neural response.
// A wider three-sample stencil avoids depending on a single noisy texel.
fn field_slope(pos: vec2<f32>, channel_id: u32, radius: f32) -> vec2<f32> {
    let dx=vec2<f32>(radius,0.0); let dy=vec2<f32>(0.0,radius);
    let sx=vec2<f32>(radius*0.5,0.0); let sy=vec2<f32>(0.0,radius*0.5);
    let gx=(sample_field(pos+dx,channel_id)*2.0+sample_field(pos+dx+sy,channel_id)+sample_field(pos+dx-sy,channel_id)
           -sample_field(pos-dx,channel_id)*2.0-sample_field(pos-dx+sy,channel_id)-sample_field(pos-dx-sy,channel_id))*0.25;
    let gy=(sample_field(pos+dy,channel_id)*2.0+sample_field(pos+dy+sx,channel_id)+sample_field(pos+dy-sx,channel_id)
           -sample_field(pos-dy,channel_id)*2.0-sample_field(pos-dy+sx,channel_id)-sample_field(pos-dy-sx,channel_id))*0.25;
    return vec2<f32>(gx,gy);
}
// Field-only ecological traits: three chemical affinities and a density preference.
// Independent genes, inherited separately from neural weights. No direct neighbor queries.
const BANK_SIZE: u32 = 0u;
fn genome_index(id:u32) -> u32 {
    if BANK_SIZE == 0u {return id;}
    return cells[id].immigrants; // bank index in closed, frozen worlds
}
fn traits(id:u32) -> vec4<f32> {
    let b=genome_index(id)*GENE_STRIDE+P;
    return vec4<f32>(weight_at(b),weight_at(b+1u),weight_at(b+2u),weight_at(b+3u));
}
fn medium_density(pos:vec2<f32>)->f32 {
    if !field_enabled(1u) {return 0.0;}
    let v=pos*0.5;let p=floor(v);let q=fract(v);let x=i32(p.x);let y=i32(p.y);
    let a=f32(mid_field[level_index(x,y,2u)].v[1]);let b=f32(mid_field[level_index(x+1,y,2u)].v[1]);
    let c=f32(mid_field[level_index(x,y+1,2u)].v[1]);let d=f32(mid_field[level_index(x+1,y+1,2u)].v[1]);
    return mix(mix(a,b,q.x),mix(c,d,q.x),q.y)/(4.0*f32(density_units())*select(1.0,7.0,MEDIUM_FLOW>0u));
}
fn density_potential(pos:vec2<f32>) -> f32 {
    let fine=local_density(pos);
    if cfg.sensor_frame==3u && cfg.native_fields==1u {return fine-0.72*medium_density(pos);}
    let med=(fine+local_density(pos+vec2<f32>(3.0,0.0))+local_density(pos-vec2<f32>(3.0,0.0))+
        local_density(pos+vec2<f32>(0.0,3.0))+local_density(pos-vec2<f32>(0.0,3.0)))*0.2;
    return fine-0.72*med;
}
fn niche_force(pos:vec2<f32>,gene:f32) -> vec2<f32> {
    let u=density_potential(pos);let preferred=0.15+(gene+1.0)*0.8;
    let q=(u-preferred)/0.55;
    let grad=vec2<f32>(density_potential(pos+vec2<f32>(1.0,0.0))-density_potential(pos-vec2<f32>(1.0,0.0)),density_potential(pos+vec2<f32>(0.0,1.0))-density_potential(pos-vec2<f32>(0.0,1.0)))*0.5;
    return clamp(-q*exp(-0.5*q*q)*grad/0.55,vec2<f32>(-1.0),vec2<f32>(1.0));
}
fn metabolic_efficiency(pos:vec2<f32>,gene:vec3<f32>) -> f32 {
    let signal=vec3<f32>(sample_field(pos,2u),sample_field(pos,3u),sample_field(pos,4u));
    let match_value=dot(gene,signal)/(length(signal)+0.25);
    // Conversion loss is heat, not an invented energy source. At zero strength, exact old gain.
    let efficiency=0.6+0.4*clamp(match_value,-1.0,1.0);
    return mix(1.0,efficiency,f32(cfg.chemistry_strength)/100.0);
}
// Bounded odd activation; avoids backend-specific tanh implementation.
fn squash(x: f32) -> f32 { return x/(1.0+abs(x)); }
fn neural_activation(x:f32)->f32 {if NEURAL_TANH==1u {return tanh(clamp(x,-12.0,12.0));}return squash(x);}
@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x;
    if j<field_slots() {
        atomicStore(&acc[j].demand,0u); atomicStore(&acc[j].used,0u);
        atomicStore(&acc[j].density,0u); atomicStore(&acc[j].recycle,0u);
        for(var c=0u;c<13u;c++){atomicStore(&acc[j].signal[c],0);}
        atomicStore(&acc[j].reserve_demand,0u); atomicStore(&acc[j].reserve_used,0u); atomicStore(&acc[j].reserve_gift,0u);
    }
    if j==0u {atomicStore(&birth[cfg.cap].winner,0u);}
    if j<cfg.cap { atomicStore(&birth[j].winner,NONE); birth[j].target_slot=NONE; }
}
// Three moving Gaussian sources. Shared seed and tick give all worlds the same forcing.
fn source_at(pos: vec2<f32>) -> i32 {
    if cfg.supply==0u {return 0;}
    let epoch=cfg.tick/cfg.source_period;
    let t=f32(cfg.tick%cfg.source_period)/f32(cfg.source_period);
    let blend=t*t*(3.0-2.0*t);
    let g=f32(cfg.grid);
    let sigma=max(1.0,f32(cfg.source_radius));
    var sum=0.0;
    let count=select(cfg.source_count,clamp((3u*cfg.grid*cfg.grid+2048u)/4096u,1u,48u),cfg.source_count==0u);
    for(var k=0u;k<count;k++) {
        let a=hash32(cfg.seed ^ hash32(epoch) ^ hash32(0x517cu+k));
        let b=hash32(cfg.seed ^ hash32(epoch+1u) ^ hash32(0x517cu+k));
        let p0=vec2<f32>(rand01(a),rand01(a^0xa53u))*g;
        let p1=vec2<f32>(rand01(b),rand01(b^0xa53u))*g;
        var d=p1-p0; d=d-floor(d/g+vec2<f32>(0.5))*g;
        let center=p0+d*blend;
        var dist=pos-center; dist=dist-floor(dist/g+vec2<f32>(0.5))*g;
        var intensity=1.0;
        if cfg.pulse_period>0u {
            let period=cfg.pulse_period;
            let phase=f32((cfg.tick%period+(k*period/count))%period)/f32(period);
            intensity=0.15+0.85*(1.0-abs(2.0*phase-1.0));
        }
        sum+=24.0*intensity*exp(-dot(dist,dist)/(2.0*sigma*sigma));
    }
    return i32(sum*f32(cfg.supply)/100.0);
}
@compute @workgroup_size(64)
fn diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x; if j>=field_slots() {return;}
    if j>=cfg.grid*cfg.grid {native_diffuse(j);return;}
    let x=i32(j%cfg.grid); let y=i32(j/cfg.grid);
    let n=wrap_index(x,y-1);let s=wrap_index(x,y+1);let w=wrap_index(x-1,y);let e=wrap_index(x+1,y);
    for(var c=0u;c<F;c++) {
        if signal_stride(c)>1u {continue;}
        if c!=1u && !field_enabled(c) {mid_field[j].v[c]=0;continue;}
        let v=old_field[j].v[c];
        if c==1u {mid_field[j].v[c]=v;continue;}
        // Conservative integer edge flux before source, signal decay, and clipping.
        var k=select(i32(cfg.signal_diff),i32(NUTRIENT_DIFFUSION_DIVISOR),c==0u);
        if c==15u { k=i32(cfg.reserve_diff);if CORPSE_FIELD==1u {k=16;} }
        if (cfg.morphogen_scale>0u || cfg.native_fields==1u) && c>=6u && c<=14u {k=max(8,k);}
        var z=v-4*(v/k)+old_field[n].v[c]/k+old_field[s].v[c]/k+old_field[w].v[c]/k+old_field[e].v[c]/k;
        // Optional dyadic transport: local flux plus periodically changing long-range
        // symmetric flux. Same stencil at every texel preserves signed channel sum
        // before decay; stride 1 remains active so channels do not split into sublattices.
        if cfg.native_fields==0u && cfg.smooth_transport==0u && cfg.morphogen_scale>0u && c>=2u && c<=14u && !is_polar_channel(c) {
            let tier=select(select(2u,1u,c<=10u),0u,c<=5u);
            if tier>0u {
                let exponent=1u+(cfg.tick+c)%min(5u,tier*cfg.morphogen_scale);
                let stride=i32(1u<<exponent);
                let lk=max(16,k*2);
                z+=old_field[wrap_index(x-stride,y)].v[c]/lk+old_field[wrap_index(x+stride,y)].v[c]/lk
                   +old_field[wrap_index(x,y-stride)].v[c]/lk+old_field[wrap_index(x,y+stride)].v[c]/lk-4*(v/lk);
                // Local + nonlocal outgoing fractions <= 1: local divisor >= 8 here.
            }
        }
        if c==0u {
            // Fixed smooth patchy resource supply, not a cell-specific reward.
            var injection=0;
            if cfg.supply>0u {
                if cfg.resource_mode==2u {injection=source_at(vec2<f32>(f32(x)+0.5,f32(y)+0.5));}
                else {
                    let tile=max(1u,cfg.grid/8u);
                    let resource_patch=hash32(u32(x)/tile+131u*(u32(y)/tile)+cfg.seed)%9u;
                    let source_units=select(3+i32(resource_patch),0,cfg.resource_mode==1u && resource_patch<6u);
                    injection=source_units*i32(cfg.supply)/100;
                }
            }
            if cfg.resource_decay>1u {let life=i32(cfg.resource_decay);z=max(0,z-(z+life-1)/life);}
            if RESOURCE_THERMOSTAT==1u {
                // Scale the integer injection; rounding is intentionally part of this ecology.
                z=min(ECAP,z+i32(round(f32(injection+i32(cfg.ambient))*feedback_scale())));
            } else {z=min(ECAP,z+injection+i32(cfg.ambient));}
        } else if c==15u {
            if CORPSE_FIELD==1u {z=max(0,z-(max(z,0)+32)/33);}
            else {z=z-z/i32(cfg.reserve_decay);}
        } else if is_polar_channel(c) {
            let life=i32(cfg.polar_decay);let loss=(abs(z)+life-1)/life;z-=select(-loss,loss,z>=0);
        } else {
            if cfg.native_fields==0u && cfg.morphogen_scale==0u {z=z-z/i32(cfg.signal_decay);}
            else {let derived=cfg.signal_decay*select(select(8u,3u,c<=10u),1u,c<=5u);let custom_lifetime=select(select(LONG_LIFETIME,MEDIUM_LIFETIME,c<=10u),0u,c<=5u);let lifetime=i32(select(derived,custom_lifetime,custom_lifetime>0u));
                // Round decay away from zero to avoid immortal low-amplitude residue.
                let loss=(abs(z)+lifetime-1)/lifetime;
                z-=select(-loss,loss,z>=0);
            }
        }
        mid_field[j].v[c]=z;
    }
}
// Conservative separable five-tap binomial approximation: [1,4,6,4,1]/16.
// Integer edge flux preserves signed channel mass before clipping/decay.
// Short/medium/long channels have different strides; no claims of exact spectral transport.
fn morph_stride(c:u32) -> i32 {
    if c<=5u {return 1;}
    if c<=10u {return i32(2u*cfg.morphogen_scale);}
    return i32(4u*cfg.morphogen_scale);
}
@compute @workgroup_size(64)
fn blur_horizontal(@builtin(global_invocation_id) gid:vec3<u32>) {
    let j=gid.x;if j>=cfg.grid*cfg.grid{return;}
    let x=i32(j%cfg.grid);let y=i32(j/cfg.grid);
    for(var c=0u;c<F;c++){
        let v=mid_field[j].v[c];var z=v;
        if cfg.smooth_transport==1u && cfg.morphogen_scale>0u && c>=2u && c<=14u && !is_polar_channel(c) {
            let d=morph_stride(c);
            z=v-2*(v/4)-2*(v/16)
             +mid_field[wrap_index(x-d,y)].v[c]/4+mid_field[wrap_index(x+d,y)].v[c]/4
             +mid_field[wrap_index(x-2*d,y)].v[c]/16+mid_field[wrap_index(x+2*d,y)].v[c]/16;
        }
        old_field[j].v[c]=z;
    }
}
@compute @workgroup_size(64)
fn blur_vertical(@builtin(global_invocation_id) gid:vec3<u32>) {
    let j=gid.x;if j>=cfg.grid*cfg.grid{return;}
    let x=i32(j%cfg.grid);let y=i32(j/cfg.grid);
    for(var c=0u;c<F;c++){
        let v=old_field[j].v[c];var z=v;
        if cfg.smooth_transport==1u && cfg.morphogen_scale>0u && c>=2u && c<=14u && !is_polar_channel(c) {
            let d=morph_stride(c);
            z=v-2*(v/4)-2*(v/16)
             +old_field[wrap_index(x,y-d)].v[c]/4+old_field[wrap_index(x,y+d)].v[c]/4
             +old_field[wrap_index(x,y-2*d)].v[c]/16+old_field[wrap_index(x,y+2*d)].v[c]/16;
        }
        mid_field[j].v[c]=z;
    }
}
// Appended controller parameters: per-neuron leak, identity input matrix,
// 4 independent emissions + 4 contour motors + 16 identity drives, 26x16 gain and bias maps.
fn base_parameters()->u32{return H*(I+H+1u)+O*(H+1u);}
fn identity_out_offset()->u32{return base_parameters()+17u*H;}
fn identity_gain_offset()->u32{return identity_out_offset()+24u*(H+1u);}
fn cell_extra(j:u32,k:u32)->f32{return cells[j].h[H+k];}
fn set_extra(j:u32,k:u32,v:f32){cells[j].h[H+k]=v;}
fn identity_tune(j:u32,base:u32,k:u32,y:f32)->f32 {
    if IDENTITY_ENABLED==0u {return y;}
    let at=base+identity_gain_offset()+16u*k;var gain=0.0;var bias=0.0;
    for(var q=0u;q<16u;q++){
        let z=cell_extra(j,q);gain+=weight_at(at+q)*z;bias+=weight_at(at+416u+q)*z;
    }
    return (1.0+gain)*y+bias;
}
fn developmental_weight(k:u32,r:u32)->f32 {
    let b=base_parameters();let extra=identity_out_offset();
    if k>=b && k<b+H {return -1.2+2.4*f32(r>>8u)/16777216.0;}
    var scale=0.35;
    if k<H*(I+H) {scale=0.28;}
    else if k<H*(I+H+1u) {scale=0.14;}
    else if k<b-O {scale=0.28;}
    else if k<b {scale=0.14;}
    else if k<extra {scale=0.28;}
    else if k<extra+24u*(H+1u) {scale=select(0.28,0.14,(k-extra)%(H+1u)==H);}
    if k<b || (k>=extra && k<extra+24u*(H+1u)) {scale*=f32(INITIAL_WEIGHT_PERCENT)/100.0;}
    return (f32((r&65535u)+(r>>16u))/65535.0-1.0)*2.4494897*scale;
}
@compute @workgroup_size(64)
fn propose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x; if j>=cfg.cap || cells[j].alive==0u {return;}
    if TURNOVER_RATE>0.0 {atomicAdd(&birth[cfg.cap].winner,1u);}
    let p=vec2<f32>(cells[j].x,cells[j].y);
    var dir=vec2<f32>(1.0,0.0);
    let vel=vec2<f32>(cells[j].vx,cells[j].vy);
    if cfg.sensor_frame==0u {if cfg.polar_signals==1u {dir=polar_axis(j);} else if dot(vel,vel)>0.000001 {dir=normalize(vel);}}
    let side=vec2<f32>(-dir.y,dir.x);
    // Stagger controller updates; actions persist between evaluations. Physics and
    // demand arbitration still run every tick. K=1 is the original schedule.
    if (cfg.tick%cfg.brain_period)==(j%cfg.brain_period) {
    var obs: array<f32,51>;
    let sensor_axis=sensing_axis(j,p);
    let sensor_side=vec2<f32>(-sensor_axis.y,sensor_axis.x);
    for(var c=0u;c<F;c++) {
        if cfg.sensor_frame>=2u {let v=sample_gradient(p,c);obs[c]=v.x;
            if cfg.sensor_frame==3u {let features=body_gradient_features(observation_gradient(v,c),sensor_axis,sensor_side);obs[F+c]=features.x;obs[2u*F+c]=features.y;}
            else {obs[F+c]=clamp(v.y,-1.0,1.0);obs[2u*F+c]=clamp(v.z,-1.0,1.0);}}

        else {obs[c]=sample_field(p,c);
        obs[F+c]=sample_field(p+0.70710678*(dir+side),c);
        obs[2u*F+c]=sample_field(p+0.70710678*(dir-side),c);}
    }
    obs[48]=f32(cells[j].energy)/8192.0;obs[49]=vel.x/0.5;obs[50]=vel.y/0.5;
    if cfg.sensor_frame==3u {let axis=sensor_axis;if BILATERAL_SENSING==1u {obs[49]=length(vel)/0.5;obs[50]=dot(vel,axis)/0.5;}else{obs[49]=dot(vel,axis)/0.5;obs[50]=dot(vel,vec2<f32>(-axis.y,axis.x))/0.5;}}
    let base=genome_index(j)*GENE_STRIDE; var nh: array<f32,64>;
    for(var k=0u;k<H;k++) {
        var z=weight_at(base+H*(I+H)+k);
        for(var q=0u;q<I;q++){z+=weight_at(base+k*I+q)*obs[q];}
        for(var q=0u;q<H;q++){z+=weight_at(base+H*I+k*H+q)*cells[j].h[q];}
        var leak=f32(cfg.memory_percent)/100.0;
        if DEV_CONTROLLER==1u {
            let idbase=base+base_parameters()+H+k*16u;
            for(var q=0u;q<16u;q++){z+=weight_at(idbase+q)*cell_extra(j,q);}
            // The genome supplies distinct memory time constants. Existing global memory controls their scale.
            leak=clamp(2.0*leak/(1.0+exp(-weight_at(base+base_parameters()+k))),0.0,1.0);
        }
        let candidate=neural_activation(z);
        nh[k]=select(mix(cells[j].h[k],candidate,leak),candidate,leak==1.0);
    }
    let outbase=base+H*(I+H+1u);
    for(var k=0u;k<O;k++){
        var z=weight_at(outbase+O*H+k);
        for(var q=0u;q<H;q++){z+=weight_at(outbase+k*H+q)*nh[q];}
        let y=neural_activation(z);
        if DEV_CONTROLLER==1u {cells[j].a[k]=neural_activation(identity_tune(j,base,k,z));}else{cells[j].a[k]=y;}
    }
    if DEV_CONTROLLER==1u {
        let ext=base+identity_out_offset();
        for(var k=0u;k<24u;k++){
            let row=ext+k*(H+1u);var z=weight_at(row+H);
            for(var q=0u;q<H;q++){z+=weight_at(row+q)*nh[q];}
            let y=neural_activation(z);
            if k<8u {nh[H+16u+k]=neural_activation(identity_tune(j,base,18u+k,z));}
            else {
                // Persistent, bounded identity. Dead zone prevents weak signals from erasing history.
                let push=sign(y)*max(0.0,abs(y)-0.4)/0.6;
                nh[H+k-8u]=select(0.0,clamp(cell_extra(j,k-8u)+0.03*push*f32(cfg.brain_period),-1.0,1.0),IDENTITY_ENABLED==1u);
            }
        }
    }
    cells[j].h=nh;
    }
    let fp=footprint(p);
    var demand=u32(clamp((cells[j].a[2]+1.0)*f32(cfg.uptake)*0.5,0.0,f32(cfg.uptake)));
    if DEV_LIFECYCLE==1u {
        // Nutrient-limited uptake, independent of controller. Same exact integer footprint
        // is used to apportion demand and contested grants. K_m=0.30 nominal energy units.
        var e=0.0;
        for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){
            e+=f32(max(0,mid_field[fp.ids[k]].v[0]))*f32(portion(256u,fp,k))/256.0;
        }
        demand=u32(f32(cfg.uptake)*e/(e+307.2));
    }
    if !field_enabled(0u) {demand=0u;}
    cells[j].demand=demand;
    let request=u32(max(0.0,cells[j].a[17])*f32(cfg.uptake));
    for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){
        let b=fp.ids[k];atomicAdd(&acc[b].demand,portion(demand,fp,k));
        if cfg.donation==1u && field_enabled(15u) {atomicAdd(&acc[b].reserve_demand,portion(request,fp,k));}
    }
}
fn medium_gradient(pos:vec2<f32>)->vec2<f32> {
    if !field_enabled(1u) {return vec2<f32>(0.0);}
    if cfg.native_fields==0u {return sample_gradient(pos,1u).yz;}
    let p=pos*0.5;let q=fract(p);let i=vec2<i32>(floor(p));
    let a=f32(mid_field[level_index(i.x,i.y,2u)].v[1]);
    let b=f32(mid_field[level_index(i.x+1,i.y,2u)].v[1]);
    let c=f32(mid_field[level_index(i.x,i.y+1,2u)].v[1]);
    let d=f32(mid_field[level_index(i.x+1,i.y+1,2u)].v[1]);
    let norm=8.0*f32(density_units())*select(1.0,7.0,MEDIUM_FLOW>0u);
    let g=vec2<f32>(mix(b-a,d-c,q.y),mix(c-a,d-b,q.x))/norm;
    return g/(0.08+medium_density(pos)+length(g));
}
fn contour_tangent(g:vec2<f32>,axis:vec2<f32>)->vec2<f32> {
    let n=vec2<f32>(-g.y,g.x);
    return n*dot(n,axis)/(0.02+dot(n,n));
}
fn relative_gradient(pos:vec2<f32>,c:u32)->vec2<f32> {
    let v=sample_gradient(pos,c);let g=v.yz/(0.08+abs(v.x));return g/(1.0+length(g));
}
fn turnover_birth_probability(j:u32,en:u32)->f32 {
    let n=f32(atomicLoad(&birth[cfg.cap].winner));
    let population_bias=population_bias_for(n);
    var score=cells[j].a[3]+0.5*tanh(f32(en)/4096.0-0.5)-population_bias;
    var beta=2.0;
    if DEV_LIFECYCLE==1u {
        // Local contact inhibition and soft nutrition, not a morphology reward.
        score=cells[j].a[3]+0.25*tanh(f32(en)/2406.0-0.5)-1.2*max(local_density(vec2<f32>(cells[j].x,cells[j].y))-1.05,0.0)-population_bias;
        beta=2.5;
    }
    return TURNOVER_RATE/(1.0+exp(-clamp(beta*score,-12.0,12.0)));
}
fn turnover_draw(j:u32)->f32{return rand01(hash32(cfg.seed^0xb54cda56u)^hash32(cfg.tick)^hash32(j)^hash32(cells[j].born));}
@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x; if j>=cfg.cap || cells[j].alive==0u {return;}
    let pos=vec2<f32>(cells[j].x,cells[j].y);let fp=footprint(pos);
    let d=cells[j].demand;
    var en=cells[j].energy;var nutrient_gain=0u;
    let request=u32(max(0.0,cells[j].a[17])*f32(cfg.uptake));
    for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){
        let loc=fp.ids[k];let want=portion(d,fp,k);let total=atomicLoad(&acc[loc].demand);
        let available=u32(max(0,mid_field[loc].v[0]));
        if total>0u {let got=want*min(total,available)/total;atomicAdd(&acc[loc].used,got);nutrient_gain+=got;}
        if cfg.donation==1u && field_enabled(15u) {
            let pool=u32(max(0,mid_field[loc].v[15]));let requested=atomicLoad(&acc[loc].reserve_demand);
            if requested>0u {let grant=portion(request,fp,k)*min(pool,requested)/requested;en+=grant;atomicAdd(&acc[loc].reserve_used,grant);}
        }
    }
    if QUORUM_METABOLISM==1u {
        let eta=quorum_conversion(pos,j);
        en+=u32(f32(nutrient_gain)*eta.x);
        en-=min(en,u32(f32(nutrient_gain)*eta.y));
    } else if cfg.chemistry_strength>0u {en+=min(nutrient_gain,u32(f32(nutrient_gain)*metabolic_efficiency(pos,traits(j).xyz)));}else{en+=nutrient_gain;}
    var velocity=vec2<f32>(cells[j].vx,cells[j].vy)*0.75+0.125*vec2<f32>(cells[j].a[0],cells[j].a[1]);
    var effort=0.125*vec2<f32>(cells[j].a[0],cells[j].a[1]);
    let local_axis=sensing_axis(j,pos);
    if cfg.sensor_frame==3u {
        let axis=local_axis;
        var motor=cells[j].a[0]*axis+cells[j].a[1]*relative_gradient(pos,0u)+cells[j].a[7]*relative_gradient(pos,1u)+cells[j].a[8]*relative_gradient(pos,2u)+cells[j].a[9]*relative_gradient(pos,7u)+cells[j].a[10]*relative_gradient(pos,11u);
        if INDEPENDENT_STEERING==1u {
            // Dedicated motor lanes 0,1,7..10. Chemical outputs never double as motor coefficients.
            motor=0.45*cells[j].a[0]*axis+cells[j].a[1]*relative_gradient(pos,0u)+cells[j].a[7]*relative_gradient(pos,1u)+cells[j].a[8]*relative_gradient(pos,2u)+cells[j].a[9]*relative_gradient(pos,9u)+cells[j].a[10]*relative_gradient(pos,11u);
        }
        if DEV_CONTROLLER==1u && INDEPENDENT_STEERING==1u {
            let gd=medium_gradient(pos);let gm=relative_gradient(pos,7u);let gl=relative_gradient(pos,11u);let gh=relative_gradient(pos,12u);
            motor+=cells[j].a[7]*(gd-relative_gradient(pos,1u));
            motor+=0.45*(cell_extra(j,20u)*contour_tangent(gd,axis)+cell_extra(j,21u)*contour_tangent(gm,axis)+cell_extra(j,22u)*contour_tangent(gl,axis)+cell_extra(j,23u)*contour_tangent(gh,axis));
            effort=0.22*motor;
            velocity=vec2<f32>(cells[j].vx,cells[j].vy)*0.25+0.154*motor;
        }else{effort=0.19*motor/(max(1.0,length(motor)));velocity=vec2<f32>(cells[j].vx,cells[j].vy)*0.68+0.19*motor/(max(1.0,length(motor)));}
    }
    // Opt-in field mechanics: short-range density pressure, signed long-range density
    // affinity (output 7), and signed chemotaxis toward signal 1 (output 8).
    // All read immutable mid_field; no direct cell query, bond or scripted alignment.
    if (field_enabled(1u)&&(cfg.pressure>0u||cfg.affinity>0u))||(field_enabled(2u)&&cfg.chemotaxis>0u) {
        let pos=vec2<f32>(cells[j].x,cells[j].y);
        if cfg.pressure>0u && field_enabled(1u) {
            if DEV_LIFECYCLE==1u {
                // Peer-style steric crowding threshold, analytic local gradient. No attractive term.
                let density_obs=sample_gradient(pos,1u)*8.0;
                let soft=max(density_obs.x-0.735,0.0);let hard=max(density_obs.x-1.05,0.0);
                let repulse=0.01*f32(cfg.pressure)*(0.4*min(soft,2.0)+min(hard,6.0));
                let g=density_obs.yz*3.0;
                velocity-=repulse*g/(1.0+length(g));
            }else{
                let grad=field_slope(pos,1u,1.0)*8.0;
                velocity-=0.00125*f32(cfg.pressure)*vec2<f32>(squash(grad.x),squash(grad.y));
            }
        }
        if cfg.affinity>0u && field_enabled(1u) {
            let grad=field_slope(pos,1u,f32(cfg.reach))*8.0;
            velocity+=0.0025*f32(cfg.affinity)*cells[j].a[7]*vec2<f32>(squash(grad.x),squash(grad.y));
        }
        if cfg.chemotaxis>0u && field_enabled(2u) {
            let grad=field_slope(pos,2u,f32(cfg.reach))*4.0;
            velocity+=0.0025*f32(cfg.chemotaxis)*cells[j].a[8]*vec2<f32>(squash(grad.x),squash(grad.y));
        }
        velocity=clamp(velocity,vec2<f32>(-0.5),vec2<f32>(0.5));
    }
    if cfg.niche_strength>0u && field_enabled(1u) {velocity=clamp(velocity+0.003*f32(cfg.niche_strength)*niche_force(pos,traits(j).w),vec2<f32>(-0.5),vec2<f32>(0.5));}
    // Neural output 16 is a signed susceptibility, not compulsory flocking.
    // No external target direction or partner identity. Old field is immutable during settle.
    if cfg.polar_signals==1u && cfg.alignment_strength>0u {
        var polar=sample_polar(pos);
        if MEDIUM_FLOW==2u {polar=sample_flow(pos);}
        velocity=clamp(velocity+0.0025*f32(cfg.alignment_strength)*cells[j].a[16]*polar/(1.0+length(polar)),vec2<f32>(-0.5),vec2<f32>(0.5));
    }
    if cfg.sensor_frame==3u {velocity=velocity/max(1.0,length(velocity)/select(0.5,0.55,DEV_LIFECYCLE==1u));}
    let local_count=max(0.0,local_density(pos)-1.0);
    let age_fee=cfg.basal*min(4000u,min(cells[j].age,100000u)*cfg.age_cost/1000u)/1000u;
    var movement_fee=u32(f32(cfg.move_cost)*(abs(velocity.x)+abs(velocity.y)));
    if EFFORT_METABOLISM==1u {movement_fee=u32(f32(cfg.move_cost)*dot(effort,effort));}
    let cost=cfg.basal+age_fee+movement_fee+u32(f32(cfg.crowd)*min(32.0,local_count));
    if en<=cost && (TURNOVER_RATE==0.0 || ENERGY_GATED_TURNOVER==1u) {deposit_corpse(fp);cells[j].energy=0u;cells[j].alive=0u;cells[j].deaths+=1u;return;}
    en-=min(en,cost);
    if TURNOVER_RATE>0.0 {
        let probability=turnover_birth_probability(j,en);let draw=turnover_draw(j);
        if draw<TURNOVER_RATE-probability {
            recycle_energy(select(en,en*65u/100u,DEV_LIFECYCLE==1u),fp);deposit_corpse(fp);cells[j].energy=0u;cells[j].alive=0u;cells[j].deaths+=1u;return;
        }
        if DEV_LIFECYCLE==1u {cells[j].demand=select(0u,1u,draw>=1.0-probability);}
    }
    if cfg.max_age>0u && cells[j].age+1u>=cfg.max_age {recycle_energy(select(en,en*65u/100u,DEV_LIFECYCLE==1u),fp);deposit_corpse(fp);cells[j].energy=0u;cells[j].alive=0u;cells[j].deaths+=1u;return;}
    // Excess cell energy goes back into the field; motion and maintenance dissipate energy.
    let energy_cap=select(8192u,5120u,DEV_LIFECYCLE==1u);
    if en>energy_cap {recycle_energy(en-energy_cap,fp);en=energy_cap;}
    if cfg.polar_signals==1u {
        let previous=local_axis;
        let heading_goal=unit_or(velocity,previous);
        let turn=f32(cfg.polar_turn)/100.0;
        let axis=unit_or(previous*(1.0-turn)+heading_goal*turn,previous);
        cells[j].polarity_x=axis.x;cells[j].polarity_y=axis.y;
    }
    cells[j].vx=velocity.x;cells[j].vy=velocity.y;
    cells[j].x=wrap_pos(cells[j].x+velocity.x);cells[j].y=wrap_pos(cells[j].y+velocity.y);
    let dest=footprint(vec2<f32>(cells[j].x,cells[j].y));
    // Thirteen signed signals have a small energy cost; no predefined cooperative reward.
    // In polar mode, the last two scalar secretion outputs become a signed
    // orientation emission and signed response. Pay for both vector components.
    if cfg.polar_signals==1u && field_enabled(13u) && field_enabled(14u) {
        let vector_units=polar_axis(j)*cells[j].a[15]*f32(EMISSION_UNITS);
        let sx=i32(vector_units.x);let sy=i32(vector_units.y);
        let fee=u32(ceil(length(vec2<f32>(f32(sx),f32(sy)))/f32(EMISSION_COST_DIVISOR)));
        if en>fee || (DEV_LIFECYCLE==1u && TURNOVER_RATE>0.0 && ENERGY_GATED_TURNOVER==0u) {en-=min(en,fee);
            for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){
                let ax=signed_portion(sx,dest,k);let ay=signed_portion(sy,dest,k);
                if ax!=0 {atomicAdd(&acc[dest.ids[k]].signal[11],ax);}
                if ay!=0 {atomicAdd(&acc[dest.ids[k]].signal[12],ay);}
            }
        }
    }
    for(var c=0u;c<select(13u,11u,cfg.polar_signals==1u);c++){
        if !field_enabled(c+2u) {continue;}
        var emission=cells[j].a[4u+c];
        if INDEPENDENT_STEERING==1u && c>=3u && c<=6u {
            if DEV_CONTROLLER==0u {continue;}
            emission=cell_extra(j,16u+c-3u);
        }
        let amount=i32(emission*f32(EMISSION_UNITS));let fee=select(u32(abs(amount))/EMISSION_COST_DIVISOR,(u32(abs(amount))+EMISSION_COST_DIVISOR-1u)/EMISSION_COST_DIVISOR,cfg.signal_cost==1u);
        if en>fee || (DEV_LIFECYCLE==1u && TURNOVER_RATE>0.0 && ENERGY_GATED_TURNOVER==0u) {
            en-=min(en,fee);
            if amount!=0 {
                var port_pos=vec2<f32>(cells[j].x,cells[j].y);
                if cfg.directional_signals==1u {
                    // Four fixed directional ports plus isotropic channels. No neighbor identity.
                    // Ports follow heading; if stationary use the Cartesian basis.
                    var axis=vec2<f32>(1.0,0.0);
                    if cfg.polar_signals==1u {axis=polar_axis(j);}else if dot(velocity,velocity)>0.000001 {axis=normalize(velocity);}
                    let side=vec2<f32>(-axis.y,axis.x);
                    var offset=vec2<f32>(0.0);
                    switch c%5u {case 0u:{offset=axis;} case 1u:{offset=-axis;} case 2u:{offset=side;} case 3u:{offset=-side;} default:{}}
                    port_pos+=offset*0.75;
                }
                let port_fp=level_footprint(port_pos,signal_stride(c+2u));
                for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){
                    let part=signed_portion(amount,port_fp,k);
                    if part!=0 {atomicAdd(&acc[port_fp.ids[k]].signal[c],part);}
                }
            }
        }
    }
    if cfg.donation==1u && field_enabled(15u) {
        let gift=min(en-min(en,1u),u32(max(0.0,-cells[j].a[17])*f32(cfg.uptake)));
        en-=gift;for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){atomicAdd(&acc[dest.ids[k]].reserve_gift,portion(gift,dest,k));}
    }
    cells[j].energy=en;cells[j].age+=1u;
}
@compute @workgroup_size(64)
fn claim_birth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x; if j>=cfg.cap || cells[j].alive==0u {return;}
    if TURNOVER_RATE>0.0 {
        if DEV_LIFECYCLE==1u {if cells[j].demand==0u || (ENERGY_GATED_TURNOVER==1u && cells[j].energy<DIVISION_THRESHOLD) {return;}}
        else if cells[j].energy<cfg.division_cost+2u || turnover_draw(j)<1.0-turnover_birth_probability(j,cells[j].energy){return;}
    } else if cells[j].energy<DIVISION_THRESHOLD+cfg.division_cost || (select(cells[j].a[3]<-0.1,cells[j].a[3]<=0.0,ENERGY_GATED_TURNOVER==1u)) {return;}
    if cfg.birth_density>0u && local_density(vec2<f32>(cells[j].x,cells[j].y))>=f32(cfg.birth_density) {return;}
    let key=hash32(cfg.seed ^ hash32(cfg.tick) ^ hash32(j) ^ hash32(cells[j].born));
    // One deterministic proposal per eligible parent; no spinlocks, no first-writer wins.
    var target_slot=key%cfg.cap;
    // Bounded deterministic vacant-slot probing; no race-dependent allocation.
    // This changes ecology, not just performance: fewer rejected births at high occupancy.
    if DEV_LIFECYCLE==1u && TURNOVER_RATE>0.0 {
        for(var k=1u;k<8u;k++){
            if cells[target_slot].alive==0u {break;}
            target_slot=hash32(key^hash32(k))%cfg.cap;
        }
    }
    if cells[target_slot].alive==0u {
        birth[j].target_slot=target_slot;atomicMin(&birth[target_slot].winner,j);
    }
}
@compute @workgroup_size(64)
fn spawn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x;if j>=cfg.cap {return;}
    let dst=birth[j].target_slot;if dst==NONE {return;}
    if atomicLoad(&birth[dst].winner)!=j {return;}
    // All winners were alive, all targets dead after settle. No overlap between parents/targets.
    var child=cells[j];cells[j].births+=1u;child.births=cells[dst].births;child.deaths=cells[dst].deaths;if BANK_SIZE==0u {child.immigrants=cells[dst].immigrants;}let fee=select(cfg.division_cost,0u,DEV_LIFECYCLE==1u && TURNOVER_RATE>0.0);let half=(child.energy-fee)/2u;cells[j].energy-=half+fee;child.energy=half;
    let key=hash32(cfg.seed ^ hash32(cfg.tick) ^ hash32(j) ^ hash32(child.born));
    child.x=wrap_pos(child.x+(rand01(key^91u)-0.5)*1.0);
    child.y=wrap_pos(child.y+(rand01(key^173u)-0.5)*1.0);
    child.born=cfg.tick+1u;child.age=0u;child.generation+=1u;child.demand=0u;
    // Experimental inheritance. A separate random stream leaves mutation
    // draws unchanged. Only the daughter receives the bounded perturbation.
    for(var k=0u;k<H;k++){
        if DAUGHTER_NOISE < 0 {child.h[k]=0.0;}
        else if DAUGHTER_NOISE > 0 {
            let noise=2.0*rand01(key ^ hash32(0xd4710000u+k))-1.0;
            child.h[k]=clamp(child.h[k]+noise*f32(DAUGHTER_NOISE)*0.01,-1.0,1.0);
        }
    }
    if DEV_CONTROLLER==1u {
        for(var k=0u;k<16u;k++){
            let noise=(2.0*rand01(key^hash32(0x1d330000u+k))-1.0)*0.01;
            child.h[H+k]=select(0.0,clamp(child.h[H+k]+noise,-1.0,1.0),IDENTITY_ENABLED==1u);
        }
        for(var k=16u;k<24u;k++){child.h[H+k]=0.0;}
    }
    for(var k=0u;k<O;k++){child.a[k]=0.0;}
    cells[dst]=child;
    if BANK_SIZE > 0u {return;}
    for(var k=0u;k<P;k++){
        let r=hash32(key^hash32(k+1u));var w=weight_at(j*GENE_STRIDE+k);
        if cfg.controller_mode==2u {
            // Fresh random offspring: same initialization bounds, no inherited weights.
            var scale=0.0;
            if k<H*I {scale=inverseSqrt(f32(I));}
            else if k<H*(I+H) {scale=0.5*inverseSqrt(f32(H));}
            else if k>=H*(I+H+1u) && k<H*(I+H+1u)+O*H {scale=inverseSqrt(f32(H));}
            w=(2.0*rand01(r)-1.0)*scale;
            if DEV_CONTROLLER==1u {w=developmental_weight(k,r);}
        } else if cfg.controller_mode==0u && rand01(r)<cfg.mutation_rate {w=clamp(w+(rand01(r^0xa531u)-0.5)*cfg.mutation_step,-2.0,2.0);}
        weight_store(dst*GENE_STRIDE+k,w);
    }
    for(var k=0u;k<4u;k++){let r=rand01(key^hash32(0x5e71u+k));var gene=weight_at(j*GENE_STRIDE+P+k);if cfg.controller_mode==2u {gene=2.0*r-1.0;}else if cfg.controller_mode==0u {gene=clamp(gene+(2.0*r-1.0)*cfg.trait_mutation,-1.0,1.0);}weight_store(dst*GENE_STRIDE+P+k,gene);}
}
// Optional external founder injection. Separate from reproduction counters.
// Each successful arrival adds exactly 2048 external energy units. No preferential placement.
@compute @workgroup_size(64)
fn immigrate(@builtin(global_invocation_id) gid:vec3<u32>) {
    if gid.x!=0u || cfg.immigration_period==0u {return;}
    if (cfg.tick+1u)%cfg.immigration_period!=0u {return;}
    let key=hash32(cfg.seed^hash32(cfg.tick)^0x49b2a71du);
    let dst=key%cfg.cap;if cells[dst].alive!=0u{return;}
    var newcomer:Cell;
    newcomer.x=rand01(key^0x2a8u)*f32(cfg.grid);newcomer.y=rand01(key^0xb31u)*f32(cfg.grid);
    if cfg.polar_signals==1u {let angle=rand01(key^0xa17cu)*6.283185307;newcomer.polarity_x=cos(angle);newcomer.polarity_y=sin(angle);
    }
    newcomer.alive=1u;newcomer.energy=2048u;newcomer.founder=cfg.cap+cfg.tick+1u;newcomer.born=cfg.tick+1u;
    newcomer.births=cells[dst].births;newcomer.deaths=cells[dst].deaths;newcomer.immigrants=cells[dst].immigrants+1u;
    cells[dst]=newcomer;
    for(var k=0u;k<P;k++){
        let rv=hash32(key^hash32(k+1u));var scale=0.0;
        if k<H*I {scale=inverseSqrt(f32(I));}
        else if k<H*(I+H) {scale=0.5*inverseSqrt(f32(H));}
        else if k>=H*(I+H+1u) && k<H*(I+H+1u)+O*H {scale=inverseSqrt(f32(H));}
        var w=(2.0*rand01(rv)-1.0)*scale;
        if DEV_CONTROLLER==1u {w=developmental_weight(k,rv);}
        weight_store(dst*GENE_STRIDE+k,w);
    }
    for(var k=0u;k<4u;k++){weight_store(dst*GENE_STRIDE+P+k,2.0*rand01(key^hash32(0x5e71u+k))-1.0);}
}
@compute @workgroup_size(64)
fn deposit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x;if j>=cfg.cap || cells[j].alive==0u {return;}
    // Exact post-lifecycle population, in a spare medium accumulator lane.
    if RESOURCE_THERMOSTAT==1u || POPULATION_PI==1u {atomicAdd(&acc[cfg.grid*cfg.grid].reserve_used,1u);}
    let fp=footprint(vec2<f32>(cells[j].x,cells[j].y));
    for(var k=0u;k<select(1u,4u,cfg.cic==1u);k++){
        let mass=portion(density_units(),fp,k);
        atomicAdd(&acc[fp.ids[k]].density,mass);
        if MEDIUM_FLOW>0u {
            // Collapse the same four fine contributions into 2x2 blocks.
            let id=fp.ids[k];
            let m=level_offset(2u)+(id/cfg.grid/2u)*(cfg.grid/2u)+(id%cfg.grid)/2u;
            atomicAdd(&acc[m].density,mass);
            if MEDIUM_FLOW==2u && field_enabled(16u) {
                atomicAdd(&acc[m].signal[0],i32(round(2.0*f32(mass)*cells[j].vx)));
                atomicAdd(&acc[m].signal[1],i32(round(2.0*f32(mass)*cells[j].vy)));
            }
        }
    }
}
@compute @workgroup_size(64)
fn finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j=gid.x;if j>=field_slots() {return;}
    if j>=cfg.grid*cfg.grid {
        let loc=native_location(j);
        let stride=loc.z;let limit=i32(8192u*stride*stride);
        if j==cfg.grid*cfg.grid && (RESOURCE_THERMOSTAT==1u || POPULATION_PI==1u) {
            let prior=vec3<i32>(old_field[j].v[0],old_field[j].v[4],old_field[j].v[5]);
            let next=feedback_next(prior,atomicLoad(&acc[j].reserve_used));
            old_field[j].v[0]=next.x;old_field[j].v[4]=next.y;old_field[j].v[5]=next.z;
            if RESOURCE_THERMOSTAT==1u {old_field[j].v[15]=thermostat_q16(next.x);}
        }
        if stride==2u && MEDIUM_FLOW>0u {
            old_field[j].v[1]=mid_field[j].v[1]+i32(atomicLoad(&acc[j].density));
            if MEDIUM_FLOW==2u {
                old_field[j].v[2]=mid_field[j].v[2]+atomicLoad(&acc[j].signal[0]);
                old_field[j].v[3]=mid_field[j].v[3]+atomicLoad(&acc[j].signal[1]);
            }
        }
        for(var c=6u;c<=14u;c++){if signal_stride(c)==stride {old_field[j].v[c]=clamp(mid_field[j].v[c]+atomicLoad(&acc[j].signal[c-2u]),-limit,limit);}}
        return;
    }
    old_field[j].v[0]=select(0,clamp(mid_field[j].v[0]-i32(atomicLoad(&acc[j].used))+i32(atomicLoad(&acc[j].recycle)),0,ECAP),field_enabled(0u));
    old_field[j].v[1]=i32(atomicLoad(&acc[j].density));
    for(var c=0u;c<13u;c++) {if signal_stride(c+2u)==1u {old_field[j].v[c+2u]=clamp(mid_field[j].v[c+2u]+atomicLoad(&acc[j].signal[c]),-8192,8192);}}
    old_field[j].v[15]=clamp(mid_field[j].v[15]-i32(atomicLoad(&acc[j].reserve_used))+i32(atomicLoad(&acc[j].reserve_gift)),0,select(ECAP,8192,CORPSE_FIELD==1u));
}

// Only used after a position intervention. Does not touch the other committed fields.
@compute @workgroup_size(64)
fn commit_density(@builtin(global_invocation_id) gid:vec3<u32>) {
    let j=gid.x;if j>=cfg.grid*cfg.grid{return;}
    old_field[j].v[1]=i32(atomicLoad(&acc[j].density));
}

// Display-only reconstruction of coarse concentrations into the fine scratch view.
// The native grid remains authoritative and is included in exact state comparisons.
@compute @workgroup_size(64)
fn project_coarse(@builtin(global_invocation_id) gid:vec3<u32>){
    let j=gid.x;if j>=cfg.grid*cfg.grid || cfg.native_fields==0u {return;}
    let pos=vec2<f32>(f32(j%cfg.grid),f32(j/cfg.grid));
    for(var c=6u;c<=14u;c++){
        let stride=signal_stride(c);if stride==1u {continue;}
        let p=pos/f32(stride);let q=fract(p);let x=i32(floor(p.x));let y=i32(floor(p.y));
        let a=f32(old_field[level_index(x,y,stride)].v[c]);let b=f32(old_field[level_index(x+1,y,stride)].v[c]);
        let d=f32(old_field[level_index(x,y+1,stride)].v[c]);let e=f32(old_field[level_index(x+1,y+1,stride)].v[c]);
        mid_field[j].v[c]=i32(round(mix(mix(a,b,q.x),mix(d,e,q.x),q.y)/f32(stride*stride)));
    }
}
