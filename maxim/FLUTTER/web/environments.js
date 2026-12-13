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
// A field is either sampled, inactive, or deliberately locked. No profile silently
// changes a controller ABI, inheritance, or experimental mechanism.
const protectedKeys=['genome_groups','founder_mode','cohort_percent','genome_seed','spatial_seed','controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','hidden_size','developmental_controller','identity_enabled','brain_period','neural_tanh','developmental_lifecycle','independent_steering','sensor_frame','polar_signals','native_fields','cic','directional_signals','quorum_metabolism','corpse_field','bilateral_sensing','resource_thermostat','population_pi','cubic_sampling','smooth_transport','morphogen_scale','signal_cost'];
const genomeKeys=new Set(['genome_groups','founder_mode','controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise']);
const experimentalKeys=new Set(['quorum_metabolism','corpse_field','bilateral_sensing','resource_thermostat','population_pi']);
const chooseOne=(a,r)=>a[Math.min(a.length-1,Math.floor(r()*a.length))];
const span=(a,b,r)=>a+(b-a)*r();
const occasionallyOff=(a,b,r)=>r()<.20?0:span(a,b,r);
// Bounded exploratory ranges, not the much broader validation/debug domain.
const samplers={
 resource_mode:(c,r)=>chooseOne([0,1,2],r), supply:(c,r)=>occasionallyOff(45,150,r), ambient:(c,r)=>span(c.supply?1:3,9,r),
 source_count:(c,r)=>chooseOne([0,2,3,4,6,8,Math.min(48,Math.max(1,Math.round(c.grid*c.grid*3/4096)))],r),
 source_radius:(c,r)=>span(Math.max(2,c.grid*.025),Math.min(128,Math.max(3,c.grid*.12)),r),source_period:(c,r)=>span(800,8000,r),pulse_period:(c,r)=>occasionallyOff(400,3500,r),resource_decay:(c,r)=>span(64,512,r),
 basal:(c,r)=>span(6,15,r),move_cost:(c,r)=>span(3,22,r),crowd:(c,r)=>span(0,4,r),max_age:(c,r)=>occasionallyOff(1200,12000,r),uptake:(c,r)=>span(55,120,r),
 donation:(c,r)=>chooseOne([0,1],r),reserve_diff:(c,r)=>span(8,96,r),reserve_decay:(c,r)=>span(64,768,r),chemistry_strength:(c,r)=>occasionallyOff(10,85,r),age_cost:(c,r)=>occasionallyOff(15,80,r),division_cost:(c,r)=>span(32,320,r),quorum_eta_percent:(c,r)=>span(100,140,r),
 immigration_period:(c,r)=>occasionallyOff(64,1200,r),birth_density:(c,r)=>occasionallyOff(2,8,r),turnover_rate:(c,r)=>span(.006,.022,r),turnover_target:(c,r)=>span(45,78,r),
 medium_flow:(c,r)=>chooseOne([0,1,2],r),signal_decay:(c,r)=>span(8,96,r),signal_diff:(c,r)=>span(4,32,r),memory_percent:(c,r)=>span(25,85,r),polar_turn:(c,r)=>span(5,45,r),polar_decay:(c,r)=>span(16,256,r),pressure:(c,r)=>span(c.developmental_lifecycle?50:0,c.developmental_lifecycle?195:60,r),reach:(c,r)=>span(1,6,r),medium_lifetime:(c,r)=>occasionallyOff(32,256,r),long_lifetime:(c,r)=>occasionallyOff(96,768,r),
 niche_strength:(c,r)=>span(5,145,r),affinity:(c,r)=>span(5,100,r),chemotaxis:(c,r)=>span(5,100,r),alignment_strength:(c,r)=>span(5,100,r)
};
function policy(key,c){
 if(genomeKeys.has(key))return 'Genome · explicit controls only';
 if(experimentalKeys.has(key))return 'Experimental switch · kept fixed';
 if(protectedKeys.includes(key))return 'Advanced / model control · kept fixed';
 if(!samplers[key])return 'Advanced · kept fixed';
 if(['source_count','source_radius','source_period','pulse_period'].includes(key)&&(!c.supply||c.resource_mode!==2))return 'Inactive without moving sources';
 if(key==='donation'&&c.corpse_field)return 'Inactive with corpse chemistry';
 if(['reserve_diff','reserve_decay'].includes(key)&&(c.corpse_field||!c.donation))return c.corpse_field?'Inactive · corpse uses fixed transport':'Inactive without reserve exchange';
 if(key==='division_cost'&&c.developmental_lifecycle&&c.turnover_rate)return 'Inactive · regulated division has no fee';
 if(key==='reach'&&!c.affinity&&!c.chemotaxis)return 'Inactive without legacy affinity / taxis';
 if(key==='chemistry_strength'&&c.quorum_metabolism)return 'Inactive with quorum metabolism';
 if(key==='quorum_eta_percent'&&!c.quorum_metabolism)return 'Inactive without quorum metabolism';
 if(key==='immigration_period'&&(c.turnover_rate||c.controller_mode===1||c.target_mode>=2))return 'Inactive with regulated turnover / frozen inheritance';
 if(['turnover_rate','turnover_target'].includes(key)&&!c.turnover_rate)return 'Inactive without regulated turnover';
 if(key==='medium_flow'&&!(c.native_fields&&c.sensor_frame===3&&c.cic))return 'Inactive without compatible native fields';
 if(['polar_turn','polar_decay'].includes(key)&&!c.polar_signals)return 'Inactive without polar field';
 if(['medium_lifetime','long_lifetime'].includes(key)&&!c.native_fields&&!c.morphogen_scale)return 'Inactive without multiscale fields';
 if(['niche_strength','affinity','chemotaxis','alignment_strength'].includes(key)&&(!c[key]||c.independent_steering&&key!=='niche_strength'||key==='alignment_strength'&&!c.polar_signals))return 'Optional force · only vary when explicitly enabled';
 return 'Randomized';
}
function randomize(c,catalog,categoryId=null,schema={},next=entropy){
 const out={...c},picks={},sampled=[],skipped={};
 // Select source mode before sampling its dependent fields. Donation before reserve.
 const order=['resource_mode','supply','ambient','donation'];
 for(const k of catalog.categories){
  if(categoryId!==null?k.id!==categoryId:k.independent)continue;
  if(k.id==='genomes'){
   const eligible=k.profiles.filter(p=>p.randomizable&&p.values.genome_groups<=c.initial&&(p.values.genome_groups>0||c.target_mode<2&&c.capacity*(c.hidden_size*(51+c.hidden_size+1)+18*(c.hidden_size+1)+(c.developmental_controller?17*c.hidden_size+24*(c.hidden_size+1)+832:0)+4)*4<=512e6)&&!(p.values.genome_groups&&c.controller_mode===1&&c.immigration_period)&&(c.target_mode<2||(p.values.genome_groups>0&&(c.target_mode!==2||p.values.genome_groups>c.slot))));
   // Explicit genome reroll changes cohort count only, not evolutionary mode or seeds.
   if(eligible.length){const p=chooseOne(eligible,next);Object.assign(out,resolve(p,c.grid));delete out.cohort_percent;picks[k.id]=p.name;sampled.push('genome_groups');}continue;
  }
  const keys=[...order.filter(x=>k.keys.includes(x)),...k.keys.filter(x=>!order.includes(x))];
  for(const key of keys){const why=policy(key,out);if(why!=='Randomized'||!schema[key]){skipped[key]=why;continue;}const [type,lo,hi]=schema[key];let value=samplers[key](out,next);value=Math.max(lo,Math.min(hi,type==='int'?Math.round(value):Math.round(value*1000000)/1000000));out[key]=value;sampled.push(key);}
  picks[k.id]=k.name;
 }
 return {config:out,picks,sampled,skipped};
}
const api={resolve,patch,scenario,match,randomize,entropy,protectedKeys,policy,samplers};if(typeof module!=='undefined')module.exports=api;else root.FlutterEnvironments=api;
})(typeof globalThis!=='undefined'?globalThis:this);
