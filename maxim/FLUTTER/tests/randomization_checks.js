/* Exercise the exact browser randomizer with both entropy and injected edge draws. */
const assert=require('node:assert/strict'),E=require('../web/environments.js');
const {catalog,configs,schema}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
let state=1234567;const deterministic=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;};
const rows=[],globalChanged=new Set(),globalSampled=new Set();for(const base of configs){let c=base;const seen=new Set();for(let i=0;i<120;i++){
 const next=i===0?()=>0:i===1?()=>.999999:deterministic;
 const r=E.randomize(c,catalog,null,schema,next);
 for(const k of [...E.protectedKeys,'grid','initial','capacity','seed','experiment_mode','perturb','weight_index','target_mode','slot','ticks','every'])assert.deepEqual(r.config[k],c[k],k);
 if(!r.config.turnover_rate)assert(!r.config.population_pi&&!r.config.resource_thermostat&&r.config.quorum_eta_percent===100);for(const key of r.sampled)assert(E.samplers[key],key);if(r.config.controller_mode===1||r.config.turnover_rate)assert.equal(r.config.immigration_period,0);assert(!('genomes' in r.picks));if(c.independent_steering)for(const key of ['affinity','chemotaxis','alignment_strength'])assert.equal(r.config[key],0);
 for(const key of Object.keys(c))if(c[key]!==r.config[key])globalChanged.add(key);for(const key of r.sampled)globalSampled.add(key);c=r.config;rows.push(c);seen.add(JSON.stringify(c));
 }assert(seen.size>100);for(const cat of catalog.categories){const r=E.randomize(base,catalog,cat.id,schema,deterministic);for(const key of Object.keys(base))if(!cat.keys.includes(key)&&key!=='cohort_percent')assert.deepEqual(r.config[key],base[key],key);rows.push(r.config);}}
assert.notDeepEqual(E.randomize(configs[0],catalog,null,schema),E.randomize(configs[0],catalog,null,schema));
const base=configs[0],active={...base,supply:100,resource_mode:2};
const r=E.randomize(active,catalog,'energy',schema,()=>.9);
for(const key of ['resource_mode','supply','ambient','source_count','source_radius','source_period','pulse_period','resource_decay'])assert(r.sampled.includes(key),key);
const pop=E.randomize(base,catalog,'population',schema,()=>.7);for(const key of ['birth_density','turnover_target','turnover_rate'])assert(pop.sampled.includes(key),key);
assert.equal(E.policy('controller_mode',base),'Genome · explicit controls only');
// New UI resets restore active numeric settings, not the historical model or genomes.
for(const base of configs){const varied=E.randomize(base,catalog,null,schema,deterministic).config;const restored=E.resetValues(varied,catalog,base);for(const k of [...E.protectedKeys,'seed','grid','initial','capacity','target_mode','slot'])assert.deepEqual(restored[k],varied[k],k);assert.equal(Boolean(restored.turnover_rate),Boolean(varied.turnover_rate));rows.push(restored);}
const conservative={...configs[0],quorum_eta_percent:100};for(let k=0;k<100;k++){const a=E.randomize(conservative,catalog,'metabolism',schema,deterministic).config;assert.equal(a.quorum_eta_percent,100);}
// The previous checks only drew each category once. Exercise every scope with
// repeated draws and both edge values, including the actual startup population.
const changedByScope={};
for(const base of configs){for(const cat of catalog.categories){
 let c=base;const coverage=new Set(),changed=new Set();
 for(let i=0;i<36;i++){
  const draw=i===0?()=>0:i===1?()=>.999999:deterministic;
  const r=E.randomize(c,catalog,cat.id,schema,draw);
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
process.stdout.write(JSON.stringify(rows));
