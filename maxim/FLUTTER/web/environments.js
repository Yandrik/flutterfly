/* Configuration operations; resolved values are reproducible. No changes to running worlds. */
(function(root){
'use strict';
function resolve(profile,grid){const v={...profile.values};if(profile.relative_radius)v.source_radius=Math.max(1,Math.min(128,Math.round(grid*profile.relative_radius)));return v;}
function choose(category,name){const p=category.profiles.find(p=>p.name===name);if(!p)throw Error('Unknown environment profile: '+name);return p;}
function patch(c,category,name){return {...c,...resolve(choose(category,name),c.grid)};}
function scenario(c,catalog,name){const s=catalog.scenarios.find(s=>s.name===name);if(!s)throw Error('Unknown environment');return catalog.categories.reduce((a,k)=>k.independent&&!s.picks[k.id]?a:patch(a,k,s.picks[k.id]||'Reference'),{...c});}
function match(c,category){return category.profiles.find(p=>Object.entries(resolve(p,c.grid)).every(([k,v])=>c[k]===v))?.name||'custom';}
// Independent entropy for every draw. Injectable source is for tests only.
function entropy(){return globalThis.crypto.getRandomValues(new Uint32Array(1))[0]/4294967296;}
// Global randomization is environmental, not an implicit genome or controller experiment.
const protectedKeys=['genome_groups','founder_mode','cohort_percent','genome_seed','spatial_seed','controller_mode','immigration_period','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','hidden_size','developmental_controller','identity_enabled','brain_period','memory_percent','neural_tanh','developmental_lifecycle','turnover_rate','independent_steering','sensor_frame','polar_signals','native_fields','cic','directional_signals','quorum_metabolism','quorum_eta_percent','corpse_field','bilateral_sensing','resource_thermostat','population_pi'];
const ranges={energy:{supply:[.65,1.35],ambient:[.65,1.35],source_radius:[.65,1.35],source_period:[.65,1.35],pulse_period:[.65,1.35],resource_decay:[.65,1.35]},metabolism:{basal:[.75,1.3],move_cost:[.65,1.35],uptake:[.7,1.3],crowd:[.65,1.35],reserve_decay:[.7,1.3],chemistry_strength:[.7,1.3],age_cost:[.7,1.3],division_cost:[.7,1.3]},population:{birth_density:[.7,1.3],turnover_target:[.8,1.2],turnover_rate:[.65,1.35]},fields:{signal_decay:[.65,1.35],signal_diff:[.65,1.35],polar_decay:[.65,1.35],polar_turn:[.65,1.35],pressure:[.65,1.35],medium_lifetime:[.65,1.35],long_lifetime:[.65,1.35],reach:[.75,1.25]}};
function randomize(c,catalog,categoryId=null,schema={},next=entropy){
 let out={...c};const picks={};
 for(const k of catalog.categories){
  if(categoryId!==null?k.id!==categoryId:k.independent)continue;
  if(k.id==='genomes'){
   const eligible=k.profiles.filter(p=>p.randomizable&&p.name!=='Reference'&&p.values.genome_groups<=c.initial&&!(p.values.genome_groups&&c.controller_mode===1&&c.immigration_period)&&(c.target_mode<2||(p.values.genome_groups>0&&(c.target_mode!==2||p.values.genome_groups>c.slot))));
   if(!eligible.length)continue;const p=eligible[Math.floor(next()*eligible.length)];out=patch(out,k,p.name);delete out.cohort_percent;picks[k.id]=p.name;continue;
  }
  // Avoid reintroducing engineered cohesion or changing sensor architecture in the reference model.
  const eligible=k.profiles.filter(p=>p.randomizable&&!(k.id==='population'&&c.controller_mode===1&&['Quiet evolution','Open ecosystem','Rapid adaptation'].includes(p.name))&&!(k.id==='fields'&&['Strong density preference','Weak coordination'].includes(p.name)&&c.niche_strength===0));
  if(!eligible.length)continue;const p=eligible[Math.floor(next()*eligible.length)];const values=resolve(p,c.grid);
  for(const [key,value] of Object.entries(values))if(!protectedKeys.includes(key))out[key]=value;
  // Respect active features and preserve the selected developmental/evolutionary regime.
  if(k.id==='population'){
   out.turnover_target=values.turnover_target;
   if(c.turnover_rate){out.turnover_rate=k.profiles[0].values.turnover_rate||c.turnover_rate;out.birth_density=c.birth_density;}
  }
  if(k.id==='fields'){
   if(c.independent_steering)for(const key of ['affinity','chemotaxis','alignment_strength','directional_signals'])out[key]=c[key];
   if(!c.polar_signals)out.alignment_strength=0;
   if(!(c.native_fields&&c.sensor_frame===3&&c.cic))out.medium_flow=0;
   if(c.niche_strength===0)out.niche_strength=0;
  }
  for(const [key,[a,b]] of Object.entries(ranges[k.id]||{})){
   if(!(out[key]>0)||!schema[key]||next()>=.65)continue;
   if(key==='turnover_rate'&&!c.turnover_rate)continue;
   if(k.id==='energy'&&['source_radius','source_period','pulse_period'].includes(key)&&(!out.supply||out.resource_mode!==2))continue;
   if(k.id==='metabolism'&&key==='reserve_decay'&&!out.donation)continue;
   if(k.id==='fields'&&['polar_turn','polar_decay'].includes(key)&&!out.polar_signals)continue;
   const [type,lo,hi]=schema[key],v=out[key]*(a+(b-a)*next());
   out[key]=Math.max(key==='resource_decay'?Math.max(2,lo):lo,Math.min(hi,type==='int'?Math.round(v):Math.round(v*1000000)/1000000));
  }
  picks[k.id]=k.id==='population'&&c.controller_mode===1?'Population dynamics':p.name;
 }
 if(out.corpse_field)out.donation=0;
 return {config:out,picks};
}
const api={resolve,patch,scenario,match,randomize,entropy,protectedKeys};if(typeof module!=='undefined')module.exports=api;else root.FlutterEnvironments=api;
})(typeof globalThis!=='undefined'?globalThis:this);
