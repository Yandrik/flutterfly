/* Exercise the exact browser randomizer with both entropy and injected edge draws. */
const assert=require('node:assert/strict'),E=require('../web/environments.js');
const {catalog,configs,schema}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
let state=1234567;const deterministic=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;};
const broad=(c,cat,scope,schema,next=E.entropy)=>E.randomize(c,cat,scope,schema,next,'broad');
const rows=[],globalChanged=new Set(),globalSampled=new Set();for(const base of configs){let c=base;const seen=new Set();for(let i=0;i<120;i++){
 const next=i===0?()=>0:i===1?()=>.999999:deterministic;
 const r=broad(c,catalog,null,schema,next);
 for(const k of [...E.protectedKeys,'grid','initial','capacity','seed','experiment_mode','perturb','weight_index','target_mode','slot','ticks','every'])assert.deepEqual(r.config[k],c[k],k);
 if(!r.config.turnover_rate)assert(!r.config.population_pi&&!r.config.resource_thermostat&&r.config.quorum_eta_percent===100);for(const key of r.sampled)assert(E.samplers[key],key);if(r.config.controller_mode===1||r.config.turnover_rate)assert.equal(r.config.immigration_period,0);assert(!('genomes' in r.picks));if(c.independent_steering)for(const key of ['affinity','chemotaxis','alignment_strength'])assert.equal(r.config[key],0);
 for(const key of Object.keys(c))if(c[key]!==r.config[key])globalChanged.add(key);for(const key of r.sampled)globalSampled.add(key);c=r.config;rows.push(c);seen.add(JSON.stringify(c));
 }assert(seen.size>100);for(const cat of catalog.categories){const r=broad(base,catalog,cat.id,schema,deterministic);for(const key of Object.keys(base))if(!cat.keys.includes(key)&&key!=='cohort_percent')assert.deepEqual(r.config[key],base[key],key);rows.push(r.config);}}
assert.notDeepEqual(broad(configs[0],catalog,null,schema),broad(configs[0],catalog,null,schema));
const base=configs[0],active={...base,supply:100,resource_mode:2};
const r=broad(active,catalog,'energy',schema,()=>.9);
for(const key of ['resource_mode','supply','ambient','source_count','source_radius','source_period','pulse_period','resource_decay'])assert(r.sampled.includes(key),key);
const pop=broad(base,catalog,'population',schema,()=>.7);for(const key of ['birth_density','turnover_target','turnover_rate'])assert(pop.sampled.includes(key),key);
assert.equal(E.policy('controller_mode',base),'Genome · explicit controls only');
// New UI resets restore active numeric settings, not the historical model or genomes.
for(const base of configs){const varied=broad(base,catalog,null,schema,deterministic).config;const restored=E.resetValues(varied,catalog,base);for(const k of [...E.protectedKeys,'seed','grid','initial','capacity','target_mode','slot'])assert.deepEqual(restored[k],varied[k],k);assert.equal(Boolean(restored.turnover_rate),Boolean(varied.turnover_rate));rows.push(restored);}
const conservative={...configs[0],quorum_eta_percent:100};for(let k=0;k<100;k++){const a=broad(conservative,catalog,'metabolism',schema,deterministic).config;assert.equal(a.quorum_eta_percent,100);}
// The previous checks only drew each category once. Exercise every scope with
// repeated draws and both edge values, including the actual startup population.
const changedByScope={};
for(const base of configs){for(const cat of catalog.categories){
 let c=base;const coverage=new Set(),changed=new Set();
 for(let i=0;i<36;i++){
  const draw=i===0?()=>0:i===1?()=>.999999:deterministic;
  const r=broad(c,catalog,cat.id,schema,draw);
  for(const key of Object.keys(c))if(!cat.keys.includes(key)&&key!=='cohort_percent')assert.deepEqual(r.config[key],c[key],cat.id+': '+key);
  for(const key of cat.keys)if(r.config[key]!==c[key])changed.add(key);
  for(const key of r.sampled)coverage.add(key);
  if(cat.id!=='genomes')assert.deepEqual(r.config.cohort_percent,c.cohort_percent);
  if(cat.id==='population'){
   if(c.cohort_percent||c.target_mode>=2)assert.equal(r.config.controller_mode,c.controller_mode);
   if(r.config.controller_mode===0)assert(r.config.mutation_budget>0||r.config.mutation_budget===-1&&r.config.mutation_rate>0);
   if(r.config.controller_mode===1||r.config.turnover_rate)assert.equal(r.config.immigration_period,0);
  }
  if(cat.id==='metabolism'){
   assert.equal(r.config.food_particles,c.food_particles);assert.equal(r.config.predation,c.predation);
   if(r.config.corpse_field)assert.equal(r.config.donation,0);
  }
  if(cat.id==='fields'){
   if(r.config.medium_flow!==2)assert.equal(r.config.flow_relax_percent,0);
   if(r.config.independent_steering)for(const k of ['affinity','chemotaxis','alignment_strength'])assert.equal(r.config[k],0);
  }
  rows.push(r.config);c=r.config;
 }
 changedByScope[cat.id]??=new Set();for(const k of changed)changedByScope[cat.id].add(k);
 if(cat.id==='population')for(const k of ['birth_density','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','turnover_target','turnover_rate'])assert(coverage.has(k),cat.id+' missing '+k);
 if(cat.id==='energy')for(const k of ['resource_mode','supply','ambient','source_count','source_radius','source_period','pulse_period','initial_nutrient','nutrient_diffusion_divisor','resource_decay'])assert(coverage.has(k),cat.id+' missing '+k);
}}
for(const k of ['controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','birth_density','turnover_target','turnover_rate','energy_gated_turnover','population_pi','immigration_period'])assert(changedByScope.population.has(k),k);
for(const k of ['genome_groups','initial_weight_percent','founder_memory_percent'])assert(changedByScope.genomes.has(k),k);
for(const [cat,keys] of Object.entries(changedByScope))if(cat!=='genomes')for(const key of keys)if(!['controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise'].includes(key))assert(globalChanged.has(key),'Missing global coverage: '+key);
console.error('Global coverage: '+JSON.stringify([...globalChanged].sort()));
console.error('Category coverage: '+JSON.stringify(Object.fromEntries(Object.entries(changedByScope).map(([k,v])=>[k,[...v].sort()]))));
// The default balanced draw is a separate policy; preserve the broad suite above.
const balancedRatios=[],broadRatios=[];
for(const base of configs){
 for(const scope of [null,...catalog.categories.map(k=>k.id)]){
  let c=base;const cat=catalog.categories.find(k=>k.id===scope);
  for(let i=0;i<36;i++){
   const draw=i===0?()=>0:i===1?()=>.999999:deterministic;
   const result=E.randomize(c,catalog,scope,schema,draw),n=result.config;
   for(const key of ['grid','initial','capacity','seed','controller_mode','energy_gated_turnover','population_pi','resource_thermostat','effort_metabolism','quorum_metabolism','corpse_field','relative_sensing','bilateral_sensing','brain_period','medium_flow'])assert.deepEqual(n[key],c[key],`balanced ${scope}: ${key}`);
   assert.equal(Boolean(n.turnover_rate),Boolean(c.turnover_rate));
   if(cat)for(const key of Object.keys(c))if(!cat.keys.includes(key)&&key!=='cohort_percent')assert.deepEqual(n[key],c[key],`balanced scope ${scope}: ${key}`);
   const e=E.survivability(n);assert(Number.isFinite(e.ratio)&&e.score>=0&&e.score<=1);
   if(scope===null){for(const key of ['genome_groups','founder_mode','cohort_percent','mutation_rate','mutation_budget','mutation_step','trait_mutation','daughter_noise'])assert.deepEqual(n[key],c[key],key);assert(n.ambient>=3&&n.basal>=8&&n.basal<=12&&n.uptake>=84);}
   rows.push(n);c=n;
  }
 }
}
const stress={...configs[0],supply:0,ambient:0};
assert.equal(E.survivability(stress).ratio,0);
assert(E.survivability({...stress,ambient:12}).ratio>E.survivability(stress).ratio);
assert(E.survivability({...stress,ambient:12,basal:100}).ratio<E.survivability({...stress,ambient:12}).ratio);
assert(E.survivability({...stress,ambient:12,capacity:25000}).ratio<E.survivability({...stress,ambient:12}).ratio);
for(let i=0;i<1000;i++){
 balancedRatios.push(E.survivability(E.randomize(configs[0],catalog,null,schema,deterministic).config).ratio);
 broadRatios.push(E.survivability(broad(configs[0],catalog,null,schema,deterministic).config).ratio);
}
const report=a=>({harsh:a.filter(x=>x<.65).length,limited:a.filter(x=>x<1.05).length,median:a.sort((a,b)=>a-b)[500]});
console.error('1000 startup-template draws, heuristic energy index only: '+JSON.stringify({balanced:report(balancedRatios),broad:report(broadRatios)}));
assert(balancedRatios.filter(x=>x<1.05).length<broadRatios.filter(x=>x<1.05).length);
process.stdout.write(JSON.stringify(rows));
