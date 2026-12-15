// Coupled ecology, optional peer-derived mechanisms. Fixed canonical field and cell ABI.
// Peer: yannik/crates/sim-core/shaders/{cell_sense_rnn,field_resolve,lifecycle_scan}.wgsl.
// The integer resource/chemical solver and FLUTTER controller inputs are not the peer ABI.
fn population_goal()->f32 {return max(1.0,f32(cfg.cap)*f32(TURNOVER_TARGET)/100.0);}
fn feedback_scale()->f32 {
    if RESOURCE_THERMOSTAT==0u {return 1.0;}
    return f32(old_field[cfg.grid*cfg.grid].v[15])/65536.0;
}
fn thermostat_q16(ratio_q16:i32)->i32 {
    let ratio=f32(ratio_q16)/65536.0;
    return i32(round(65536.0*clamp(pow(1.0/max(ratio,1.0/population_goal()),1.8),0.02,10.0)));
}
fn population_bias_for(n:f32)->f32 {
    if POPULATION_PI==0u {return 4.0*(n/population_goal()-1.0);}
    return f32(old_field[cfg.grid*cfg.grid].v[5])/65536.0;
}
// Returns EMA of population/target, integral, and PI bias; all are Q16.
fn feedback_next(prior:vec3<i32>,n:u32)->vec3<i32> {
    let ratio=f32(n)/population_goal();
    let ema=mix(f32(prior.x)/65536.0,ratio,0.06);
    var integral=f32(prior.y)/65536.0;
    var mu=0.0;
    if POPULATION_PI==1u {
        let err=ratio-1.0;
        let inv_r=1.0/max(TURNOVER_RATE,0.001);
        let prop=clamp(0.40*inv_r*err,-6.0,6.0);
        let unsat=integral+prop;
        if !(unsat>=6.0 && err>0.0) && !(unsat<=-6.0 && err<0.0) && abs(prop)<2.5 {
            integral=clamp(integral+clamp(0.05*inv_r*err,-0.35,0.35),-6.0,6.0);
        }
        mu=clamp(integral+prop,-8.0,8.0);
    }
    return vec3<i32>(i32(round(ema*65536.0)),i32(round(integral*65536.0)),i32(round(mu*65536.0)));
}
fn quorum_conversion(pos:vec2<f32>,j:u32)->vec2<f32> {
    let m=vec3<f32>(sample_field(pos,2u),sample_field(pos,3u),sample_field(pos,4u));
    var affinity=vec3<f32>(0.57735027);
    if TURNOVER_RATE==0.0 {let gene=traits(j).xyz;affinity=gene/max(length(gene),1.0);}
    var chemical=dot(affinity,m/(length(m)+0.30));
    if CORPSE_FIELD==1u {chemical-=0.30*max(sample_field(pos,15u),0.0);}
    let eta=f32(QUORUM_ETA_PERCENT)/100.0;
    return eta*vec2<f32>(max(tanh(clamp(2.8*(chemical-0.08),-10.0,10.0)),0.0),max(tanh(clamp(-2.8*chemical,-10.0,10.0)),0.0));
}
// Weber-style relative sensing with an isotropic bounded vector. The field
// ABI is FLUTTER's, so the scale is an analogue rather than peer parity.
fn observation_gradient(v:vec3<f32>,c:u32)->vec2<f32> {
    if RELATIVE_SENSING==1u {
        let g=v.yz*(f32(signal_stride(c))/(0.2+abs(v.x)));
        return g/(1.0+length(g));
    }
    return v.yz;
}
fn body_gradient_features(g:vec2<f32>,axis:vec2<f32>,side:vec2<f32>)->vec2<f32> {
    if RELATIVE_SENSING==1u {
        if BILATERAL_SENSING==1u {return vec2<f32>(length(g),dot(g,axis));}
        return vec2<f32>(dot(g,axis),dot(g,side));
    }
    if BILATERAL_SENSING==1u {return vec2<f32>(clamp(length(g)*4.0,0.0,1.0),clamp(dot(g,axis)*4.0,-1.0,1.0));}
    return vec2<f32>(clamp(dot(g,axis)*4.0,-1.0,1.0),clamp(dot(g,side)*4.0,-1.0,1.0));
}
