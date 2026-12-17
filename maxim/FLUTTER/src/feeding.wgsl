// Optional feeding system. The generated prefix supplies the canonical Cell,
// Params, Texel and Accum layout. All cross-cell reads precede cell writes.
struct Meal {
    link: u32,
    hunter: u32,
    credit: atomic<u32>,
    kills: atomic<u32>,
    grazes: atomic<u32>,
}
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> mid_field: array<Texel>;
@group(0) @binding(3) var<storage, read_write> acc: array<Accum>;
@group(0) @binding(4) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> meals: array<Meal>;
// One fixed energy-bearing pellet per fine bin, then cumulative kills and
// grazes per cell slot. All persistent words participate in checkpoints.
@group(0) @binding(6) var<storage, read_write> feeding_state: array<u32>;
// Optional transient counters grouped by inherited founder ID. This buffer is
// diagnostic only and is excluded from saved state and canonical state hashes.
@group(0) @binding(7) var<storage, read_write> lineage_metrics: array<atomic<u32>>;
fn add_lineage_metric(founder:u32,metric:u32,amount:u32){
    if LINEAGE_DIAGNOSTICS==0u || founder>=LINEAGE_FOUNDER_CAPACITY {return;}
    let index=founder*LINEAGE_METRIC_STRIDE+metric;
    var prior=atomicLoad(&lineage_metrics[index]);
    loop {
        var next=prior+amount;
        if next<prior {next=0xffffffffu;}
        if next==prior {break;}
        let result=atomicCompareExchangeWeak(&lineage_metrics[index],prior,next);
        if result.exchanged {break;}
        prior=result.old_value;
    }
}
fn mark_lineage_seen(founder:u32){
    if LINEAGE_DIAGNOSTICS==0u || founder>=LINEAGE_FOUNDER_CAPACITY {return;}
    let index=founder*LINEAGE_METRIC_STRIDE+5u;
    var prior=atomicLoad(&lineage_metrics[index]);
    loop {
        if prior!=0u {return;}
        let result=atomicCompareExchangeWeak(&lineage_metrics[index],0u,1u);
        if result.exchanged {return;}
        prior=result.old_value;
    }
}
fn fine_count()->u32 { return cfg.grid*cfg.grid; }
fn wrap_coord(x:i32)->u32 {
    if x>=0 {return u32(x)%cfg.grid;}
    let r=(0u-bitcast<u32>(x))%cfg.grid;
    return select(cfg.grid-r,0u,r==0u);
}
fn bin(x:i32,y:i32)->u32 {return wrap_coord(y)*cfg.grid+wrap_coord(x);}
fn position(i:u32)->vec2<f32>{return vec2<f32>(cells[i].x,cells[i].y);}
fn rand_hash(v:u32)->u32 {
    var x=v;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn energy_cap()->u32 {return select(8192u,5120u,DEV_LIFECYCLE==1u);}
fn nutrient_enabled()->bool {return RUNTIME_FIELDS==0u || (cfg.field_mask&1u)!=0u;}
fn corpse_enabled()->bool {return CORPSE_FIELD==1u && (RUNTIME_FIELDS==0u || (cfg.field_mask&32768u)!=0u);}
// Match existing CIC corpse partition exactly (same integer prefix rule).
fn put_corpse(p:vec2<f32>){
    let xy=vec2<i32>(floor(p));let q=fract(p);
    if cfg.cic==0u {atomicAdd(&acc[bin(xy.x,xy.y)].reserve_gift,1843u);return;}
    let a=u32(clamp((1.0-q.x)*(1.0-q.y)*256.0,0.0,256.0));
    let b=u32(clamp(q.x*(1.0-q.y)*256.0,0.0,f32(256u-a)));
    let c=u32(clamp((1.0-q.x)*q.y*256.0,0.0,f32(256u-a-b)));
    let cuts=vec4<u32>(a,a+b,a+b+c,256u);
    let ids=vec4<u32>(bin(xy.x,xy.y),bin(xy.x+1,xy.y),bin(xy.x,xy.y+1),bin(xy.x+1,xy.y+1));
    var prior=0u;
    for(var k=0u;k<4u;k++){let next=1843u*cuts[k]/256u;atomicAdd(&acc[ids[k]].reserve_gift,next-prior);prior=next;}
}
// Saturating integer sum: independent of invocation order, cannot wrap even
// when many victims share one hunter. Energy beyond the cap is dissipated.
fn add_credit(i:u32, amount:u32){
    var prior=atomicLoad(&meals[i].credit);
    loop {
        let next=min(energy_cap(),prior+amount);
        if next==prior {break;}
        let result=atomicCompareExchangeWeak(&meals[i].credit,prior,next);
        if result.exchanged {break;}
        prior=result.old_value;
    }
}
@compute @workgroup_size(64)
fn index_feeding(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=cfg.cap {return;}
    meals[i].link=0u;meals[i].hunter=0u;
    atomicStore(&meals[i].credit,0u);atomicStore(&meals[i].kills,0u);atomicStore(&meals[i].grazes,0u);
    if cells[i].alive==0u {return;}
    mark_lineage_seen(cells[i].founder);
    let p=position(i);let j=bin(i32(floor(p.x)),i32(floor(p.y)));
    meals[i].link=atomicExchange(&heads[j],i+1u);
}
// Candidate ordering is total, independent of linked-list insertion order.
// Hunt uses a 1.25-unit radius; grazing uses 0.8. Both use the existing uptake
// motor as an appetite gate. No preassigned predator or grazer species.
fn eater(p:vec2<f32>,radius:f32,prey:u32)->u32{
    let lo=vec2<i32>(floor(p-vec2<f32>(radius)));
    let hi=vec2<i32>(floor(p+vec2<f32>(radius)));
    var winner=0u;var best=0u;
    for(var y=lo.y;y<=hi.y;y++){
        for(var x=lo.x;x<=hi.x;x++){
            var cursor=atomicLoad(&heads[bin(x,y)]);
            while cursor!=0u {
                let j=cursor-1u;cursor=meals[j].link;
                if cells[j].a[2]<=0.0 {continue;}
                let en=cells[j].energy;
                // Full cells cannot gain energy from this phase. Check the
                // committed pre-feeding stock, never mutable credit counters
                // (which would make the winner depend on execution order).
                if en>=energy_cap() {continue;}
                if prey!=0u {
                    let v=prey-1u;
                    if j==v || cells[j].founder==cells[v].founder || en*100u<cells[v].energy*PREDATION_RATIO || en<=cells[v].energy {continue;}
                } else if meals[j].hunter!=0u {continue;}
                let d=abs(position(j)-p);let delta=min(d,vec2<f32>(f32(cfg.grid))-d);
                if dot(delta,delta)>radius*radius {continue;}
                if winner==0u || en>best || (en==best && j+1u<winner){winner=j+1u;best=en;}
            }
        }
    }
    return winner;
}
@compute @workgroup_size(64)
fn hunt_feeding(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=cfg.cap || cells[i].alive==0u || cells[i].energy*PREDATION_EFFICIENCY/100u==0u {return;}
    meals[i].hunter=eater(position(i),1.25,i+1u);
    if meals[i].hunter!=0u {add_lineage_metric(cells[i].founder,0u,1u);}
}
// A threatened hunter cannot eat. This conservative rule prevents chains and
// simultaneous kill/credit conflicts without a per-cell lock.
fn killed(i:u32)->bool{
    let h=meals[i].hunter;
    if h==0u {return false;}
    return meals[h-1u].hunter==0u;
}
@compute @workgroup_size(64)
fn credit_hunts(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=cfg.cap || cells[i].alive==0u || !killed(i) {return;}
    let h=meals[i].hunter-1u;
    let offered=cells[i].energy*PREDATION_EFFICIENCY/100u;
    add_credit(h,offered);
    atomicAdd(&meals[h].kills,1u);
    add_lineage_metric(cells[h].founder,1u,1u);
    add_lineage_metric(cells[i].founder,2u,1u);
    add_lineage_metric(cells[i].founder,3u,cells[i].energy);
    add_lineage_metric(cells[h].founder,4u,offered);
}
@compute @workgroup_size(64)
fn graze_feeding(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=fine_count(){return;}
    let en=feeding_state[i];
    if en>0u {
        let p=vec2<f32>(f32(i%cfg.grid)+0.5,f32(i/cfg.grid)+0.5);
        var h=0u;
        if en*FOOD_EFFICIENCY/100u>0u {h=eater(p,0.8,0u);}
        if h!=0u {add_credit(h-1u,en*FOOD_EFFICIENCY/100u);atomicAdd(&meals[h-1u].grazes,1u);feeding_state[i]=0u;}
        else {feeding_state[i]=en-min(en,FOOD_DECAY);}
        return;
    }
    // Take existing nutrient energy, not an additional energy source. The
    // settle pass has finished charging all cellular uptake before this pass.
    if !nutrient_enabled() || rand_hash(cfg.seed^rand_hash(i)^rand_hash(cfg.tick^0x5d1a7u))%1000u>=FOOD_SPAWN {return;}
    let stock=u32(max(0,mid_field[i].v[0]));
    let available=stock-min(stock,atomicLoad(&acc[i].used));
    if available>=FOOD_ENERGY {atomicAdd(&acc[i].used,FOOD_ENERGY);feeding_state[i]=FOOD_ENERGY;}
}
@compute @workgroup_size(64)
fn apply_feeding(@builtin(global_invocation_id) gid:vec3<u32>){
    let i=gid.x;if i>=cfg.cap || cells[i].alive==0u {return;}
    if killed(i){
        if corpse_enabled(){put_corpse(position(i));}
        cells[i].alive=0u;cells[i].energy=0u;cells[i].vx=0.0;cells[i].vy=0.0;cells[i].deaths+=1u;
        return;
    }
    cells[i].energy=min(energy_cap(),cells[i].energy+atomicLoad(&meals[i].credit));
    let base=fine_count()+2u*i;
    feeding_state[base]+=atomicLoad(&meals[i].kills);
    feeding_state[base+1u]+=atomicLoad(&meals[i].grazes);
}
