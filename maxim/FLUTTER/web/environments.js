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
const resetProtectedKeys=['initial_weight_percent','founder_memory_percent','energy_gated_turnover','relative_sensing','effort_metabolism','genome_groups','founder_mode','cohort_percent','genome_seed','spatial_seed','controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','hidden_size','developmental_controller','identity_enabled','brain_period','neural_tanh','developmental_lifecycle','independent_steering','sensor_frame','polar_signals','native_fields','cic','directional_signals','quorum_metabolism','corpse_field','bilateral_sensing','resource_thermostat','population_pi','cubic_sampling','smooth_transport','morphogen_scale','signal_cost'];
// Global randomization protects all inheritance and genome controls, even
// when a field is displayed in the Population category. Explicit category
// randomization is a different operation.
const genomeKeys=new Set(['initial_weight_percent','founder_memory_percent','genome_groups','founder_mode','controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise']);
// Ordinary ecology switches are not debug/ABI switches. Global draws sample
// those as well, but retain the genome and structural controls.
const ordinarySwitches=new Set(['energy_gated_turnover','population_pi','resource_thermostat','effort_metabolism','quorum_metabolism','corpse_field','relative_sensing','bilateral_sensing','brain_period']);
const protectedKeys=resetProtectedKeys.filter(k=>!ordinarySwitches.has(k));
const experimentalKeys=new Set(['food_particles','predation','energy_gated_turnover','relative_sensing','effort_metabolism','quorum_metabolism','corpse_field','bilateral_sensing','resource_thermostat','population_pi']);
const chooseOne=(a,r)=>a[Math.min(a.length-1,Math.floor(r()*a.length))];
const span=(a,b,r)=>a+(b-a)*r();
const occasionallyOff=(a,b,r)=>r()<.20?0:span(a,b,r);
// Bounded exploratory ranges, not the much broader validation/debug domain.
const samplers={
 controller_mode:(c,r)=>chooseOne([0,1],r),mutation_budget:(c,r)=>r()<.18?-1:span(.2,2.4,r),mutation_rate:(c,r)=>span(.1,2.4,r)/(c.hidden_size*(51+c.hidden_size+1)+18*(c.hidden_size+1)+(c.developmental_controller?17*c.hidden_size+24*(c.hidden_size+1)+832:0)),mutation_step:(c,r)=>span(.04,.18,r),trait_mutation:(c,r)=>span(.015,.12,r),daughter_noise:(c,r)=>chooseOne([-1,0,Math.round(span(1,24,r))],r),
 energy_gated_turnover:(c,r)=>chooseOne([0,1],r),population_pi:(c,r)=>chooseOne([0,1],r),resource_thermostat:(c,r)=>chooseOne([0,1],r),effort_metabolism:(c,r)=>chooseOne([0,1],r),quorum_metabolism:(c,r)=>chooseOne([0,1],r),corpse_field:(c,r)=>chooseOne([0,1],r),relative_sensing:(c,r)=>chooseOne([0,1],r),bilateral_sensing:(c,r)=>chooseOne([0,1],r),brain_period:(c,r)=>chooseOne([1,1,2,3,4],r),initial_weight_percent:(c,r)=>span(150,400,r),founder_memory_percent:(c,r)=>span(0,25,r),
 food_spawn_permille:(c,r)=>span(1,8,r),food_energy:(c,r)=>span(128,512,r),food_decay:(c,r)=>span(1,8,r),food_efficiency_percent:(c,r)=>span(60,100,r),predation_ratio_percent:(c,r)=>span(130,250,r),predation_efficiency_percent:(c,r)=>span(40,90,r),
 initial_nutrient:(c,r)=>span(256,1536,r),nutrient_diffusion_divisor:(c,r)=>span(5,24,r),coarse_diffusion_divisor:(c,r)=>span(5,24,r),flow_relax_percent:(c,r)=>occasionallyOff(1,8,r),division_threshold:(c,r)=>span(1600,3500,r),emission_units:(c,r)=>span(24,220,r),emission_cost_divisor:(c,r)=>span(4,32,r),
 resource_mode:(c,r)=>chooseOne([0,1,2],r), supply:(c,r)=>occasionallyOff(45,150,r), ambient:(c,r)=>span(c.supply?1:3,9,r),
 source_count:(c,r)=>chooseOne([0,2,3,4,6,8,Math.min(48,Math.max(1,Math.round(c.grid*c.grid*3/4096)))],r),
 source_radius:(c,r)=>span(Math.max(2,c.grid*.025),Math.min(128,Math.max(3,c.grid*.12)),r),source_period:(c,r)=>span(800,8000,r),pulse_period:(c,r)=>occasionallyOff(400,3500,r),resource_decay:(c,r)=>span(64,512,r),
 basal:(c,r)=>span(6,15,r),move_cost:(c,r)=>span(3,22,r),crowd:(c,r)=>span(0,4,r),max_age:(c,r)=>occasionallyOff(1200,12000,r),uptake:(c,r)=>span(55,120,r),
 donation:(c,r)=>chooseOne([0,1],r),reserve_diff:(c,r)=>span(8,96,r),reserve_decay:(c,r)=>span(64,768,r),chemistry_strength:(c,r)=>occasionallyOff(10,85,r),age_cost:(c,r)=>occasionallyOff(15,80,r),division_cost:(c,r)=>span(32,320,r),quorum_eta_percent:(c,r)=>c.quorum_eta_percent===100||!c.turnover_rate||c.food_particles||c.predation?100:span(101,140,r),
 immigration_period:(c,r)=>occasionallyOff(64,1200,r),birth_density:(c,r)=>occasionallyOff(2,8,r),turnover_rate:(c,r)=>span(.006,.022,r),turnover_target:(c,r)=>span(45,78,r),
 medium_flow:(c,r)=>chooseOne([0,1,2],r),signal_decay:(c,r)=>span(8,96,r),signal_diff:(c,r)=>span(4,32,r),memory_percent:(c,r)=>span(25,100,r),polar_turn:(c,r)=>span(5,45,r),polar_decay:(c,r)=>span(16,256,r),pressure:(c,r)=>span(c.developmental_lifecycle?50:0,c.developmental_lifecycle?195:60,r),reach:(c,r)=>span(1,6,r),medium_lifetime:(c,r)=>occasionallyOff(32,256,r),long_lifetime:(c,r)=>occasionallyOff(96,768,r),
 niche_strength:(c,r)=>occasionallyOff(5,145,r),affinity:(c,r)=>occasionallyOff(5,100,r),chemotaxis:(c,r)=>occasionallyOff(5,100,r),alignment_strength:(c,r)=>occasionallyOff(5,100,r)
};
function policy(key,c){
 if(genomeKeys.has(key))return 'Genome · explicit controls only';
 if(experimentalKeys.has(key))return 'Experimental switch · kept fixed';
 if(resetProtectedKeys.includes(key))return 'Advanced / model control · kept fixed';
 if(key.startsWith('food_')&&!c.food_particles)return 'Inactive without food';
 if(key.startsWith('predation_')&&!c.predation)return 'Inactive without predation';
 if(!samplers[key])return 'Advanced · kept fixed';
 if(['source_count','source_radius','source_period','pulse_period'].includes(key)&&(!c.supply||c.resource_mode!==2))return 'Inactive without moving sources';
 if(key==='donation'&&c.corpse_field)return 'Inactive with corpse chemistry';
 if(['reserve_diff','reserve_decay'].includes(key)&&(c.corpse_field||!c.donation))return c.corpse_field?'Inactive · corpse uses fixed transport':'Inactive without reserve exchange';
 if(key==='division_cost'&&c.developmental_lifecycle&&c.turnover_rate)return 'Inactive · regulated division has no fee';
 if(key==='reach'&&!c.affinity&&!c.chemotaxis)return 'Inactive without legacy affinity / taxis';
 if(key==='chemistry_strength'&&c.quorum_metabolism)return 'Inactive with quorum metabolism';
 if(key==='quorum_eta_percent'&&!c.quorum_metabolism)return 'Inactive without quorum metabolism';
 if(key==='quorum_eta_percent'&&(c.quorum_eta_percent===100||!c.turnover_rate||c.food_particles||c.predation))return 'Conservative energy cap (fixed)';
 if(key==='immigration_period'&&(c.turnover_rate||c.controller_mode===1||c.target_mode>=2))return 'Inactive with regulated turnover / frozen inheritance';
 if(['turnover_rate','turnover_target'].includes(key)&&!c.turnover_rate)return 'Inactive without regulated turnover';
 if(key==='initial_nutrient'&&c.initial_nutrient<0)return 'Legacy initial landscape · kept fixed';
 if(key==='coarse_diffusion_divisor'&&(!c.native_fields||!c.coarse_diffusion_divisor))return 'Legacy / inactive coarse spread';
 if(key==='flow_relax_percent'&&(!c.flow_relax_percent||c.medium_flow!==2))return 'Optional flow relaxation · only vary when enabled';
 if(key==='division_threshold'&&c.turnover_rate&&!c.energy_gated_turnover)return 'Inactive in ungated turnover';
 if(key==='medium_flow'&&c.flow_relax_percent)return 'Required by flow relaxation';
 if(key==='medium_flow'&&!(c.native_fields&&c.sensor_frame===3&&c.cic))return 'Inactive without compatible native fields';
 if(['polar_turn','polar_decay'].includes(key)&&!c.polar_signals)return 'Inactive without polar field';
 if(['medium_lifetime','long_lifetime'].includes(key)&&!c.native_fields&&!c.morphogen_scale)return 'Inactive without multiscale fields';
 if(['niche_strength','affinity','chemotaxis','alignment_strength'].includes(key)&&(!c[key]||c.independent_steering&&key!=='niche_strength'||key==='alignment_strength'&&!c.polar_signals))return 'Optional force · only vary when explicitly enabled';
 return 'Randomized';
}
// A selected category can change ordinary choices in that category. Keep the
// original policy for Reset, and explicitly distinguish disabled-but-stored
// parameters from debug/architecture controls and incompatible choices.
const localPopulation=new Set(['controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','energy_gated_turnover','population_pi']);
const latentKeys=new Set(['source_count','source_radius','source_period','pulse_period','initial_nutrient','food_spawn_permille','food_energy','food_decay','food_efficiency_percent','predation_ratio_percent','predation_efficiency_percent','reserve_diff','reserve_decay','division_cost','division_threshold','turnover_target','polar_turn','polar_decay','medium_lifetime','long_lifetime','chemistry_strength','reach']);
function requiresTurnover(c){return !!(c.resource_thermostat||c.population_pi||c.quorum_metabolism&&c.quorum_eta_percent>100);}
function privateFits(c){const h=c.hidden_size,p=h*(51+h+1)+18*(h+1)+(c.developmental_controller?17*h+24*(h+1)+832:0);return c.capacity*(p+4)*4<=512e6;}
function randomPolicy(key,c,categoryId=null,global=false){
 if(global&&genomeKeys.has(key))return 'Genome protected by global randomization';
 if(categoryId==='population'&&localPopulation.has(key)){
  if(key==='controller_mode'&&(c.target_mode>=2||c.cohort_percent))return 'Locked by custom bank or intervention';
  if(key==='controller_mode'&&c.controller_mode===1&&!privateFits(c))return 'Private genomes exceed exploration memory budget';
  if(key==='controller_mode'&&c.controller_mode===2)return 'Fresh offspring control (fixed)';
  if(key==='energy_gated_turnover'&&!c.developmental_lifecycle)return 'Requires developmental lifecycle';
  if(key==='population_pi'&&(!c.native_fields||!c.turnover_rate))return 'Requires regulated native fields';
  if(['mutation_budget','mutation_rate','mutation_step','trait_mutation'].includes(key)&&c.controller_mode!==0)return 'Randomized (stored; inheritance inactive)';
  if(key==='mutation_rate'&&c.mutation_budget>=0)return 'Randomized (stored; budget takes priority)';
  return 'Randomized';
 }
 if(categoryId==='metabolism'&&['effort_metabolism','quorum_metabolism','corpse_field'].includes(key))return 'Randomized';
 if(categoryId==='metabolism'&&key==='quorum_eta_percent'&&c.quorum_eta_percent>100&&!c.food_particles&&!c.predation&&c.turnover_rate)return c.quorum_metabolism?'Randomized':'Randomized (stored; quorum inactive)';
 if(categoryId==='metabolism'&&key==='donation'&&c.corpse_field)return 'Required off with corpse chemistry';
 if(categoryId==='fields'&&['relative_sensing','brain_period','niche_strength'].includes(key))return 'Randomized';
 if(categoryId==='fields'&&key==='medium_flow')return c.native_fields&&c.sensor_frame===3&&c.cic?'Randomized':'Requires compatible native fields';
 if(categoryId==='fields'&&key==='flow_relax_percent')return c.medium_flow===2?'Randomized':'Requires momentum field';
 if(categoryId==='fields'&&key==='coarse_diffusion_divisor')return c.native_fields?'Randomized':'Requires native fields';
 if(categoryId==='fields'&&['affinity','chemotaxis','alignment_strength'].includes(key))return c.independent_steering?'Locked by independent steering':key==='alignment_strength'&&!c.polar_signals?'Requires polar field':'Randomized';
 if(categoryId==='fields'&&key==='bilateral_sensing')return c.sensor_frame===3&&c.polar_signals&&!c.directional_signals?'Randomized':'Requires compatible polar sensing';
 if(categoryId==='energy'&&key==='resource_thermostat')return c.native_fields&&c.turnover_rate?'Randomized':'Requires regulated native fields';
 if(categoryId==='genomes'&&['genome_groups','initial_weight_percent','founder_memory_percent'].includes(key))return 'Randomized';
 if(categoryId==='genomes'&&key==='founder_mode')return 'Legacy founder control (excluded)';
 if(categoryId==='population'&&key==='turnover_rate')return !global&&requiresTurnover(c)?'Randomized (regulated ecology required)':'Randomized';
 if(categoryId==='population'&&key==='immigration_period'&&(c.turnover_rate||c.controller_mode===1||c.target_mode>=2))return 'Required off with turnover or frozen inheritance';
 const why=policy(key,c);
 if((latentKeys.has(key)&&why.startsWith('Inactive'))||(key==='initial_nutrient'&&why.startsWith('Legacy')))return 'Randomized (stored): '+why;
 return why;
}
// A screening index, not a biological survival model. Use the expected spatial
// resource injection from sim.wgsl at the configured population, a nominal
// maintenance budget, and explicit illustrative capture/uptake assumptions.
// Does not infer genome behavior, predict extinction, or change manual inputs.
const bounded=(v,a,b)=>Math.max(a,Math.min(b,v));
const positive=(v,fallback=0)=>Number.isFinite(Number(v))?Math.max(0,Number(v)):fallback;
function automaticSources(grid){return bounded(Math.floor((3*grid*grid+2048)/4096),1,48);}
function averagePatchSupply(c){
 const supply=positive(c.supply)/100,grid=Math.max(1,positive(c.grid,1));
 if(!supply)return 0;
 if(c.resource_mode!==2){let total=0;for(let k=0;k<9;k++)total+=c.resource_mode===1&&k<6?0:Math.floor((3+k)*supply);return total/9;}
 const count=positive(c.source_count)||automaticSources(grid),sigma=bounded(positive(c.source_radius,1),1,grid);
 // Approximate the area integral of each wrapped Gaussian. Pulses average
 // 0.575 in the source shader. Integer injection truncation is approximated.
 const coverage=Math.min(1,2*Math.PI*(sigma/grid)**2);
 return Math.max(0,24*count*coverage*(c.pulse_period ? 0.575 : 1)*supply-.5);
}
function survivability(c){
 const area=Math.max(1,positive(c.grid,1)**2),regulated=positive(c.turnover_rate)>0;
 const target=regulated?positive(c.capacity)*positive(c.turnover_target)/100:0;
 const population=Math.max(1,positive(c.initial),target),density=population/area;
 // Nominal costs at age 500, moderate movement/effort and excess local density.
 // Real maintenance can be much higher (old age, crowded regions, emission).
 const basal=Math.max(1,positive(c.basal,1)),ageMultiplier=Math.min(4,500*positive(c.age_cost)/1e6);
 const upkeep=basal*(1+ageMultiplier)+.25*positive(c.move_cost)+positive(c.crowd)*Math.max(0,density-1)+1;
 const patches=averagePatchSupply(c),injection=positive(c.ambient)+patches;
 const supplyRatio=.75*injection/density/upkeep;
 // 75% illustrative resource capture and 50% uptake utilization. Not a
 // measured assimilation efficiency, particularly for quorum controllers.
 const uptakeRatio=.75*.5*positive(c.uptake)/upkeep;
 const ratio=Math.min(supplyRatio,uptakeRatio),score=bounded(.5+Math.log2(Math.max(.25,ratio))*.25,0,1);
 const label=ratio<.65?'Harsh':ratio<1.05?'Limited':ratio<2?'Supported':'Ample';
 return {ratio,score,label,population,regulated,upkeep,patches,supplyRatio,uptakeRatio};
}
// Balanced is the default for interactive ecology experiments. Preserve the
// selected model/feedback switches and avoid simultaneously sampling extreme
// food scarcity and extreme expenditure. Broad exploration remains opt-in.
const balancedRanges={
 supply:[30,90],ambient:[3,7],source_period:[1800,7000],resource_decay:[160,480],
 initial_nutrient:[640,1400],nutrient_diffusion_divisor:[6,16],coarse_diffusion_divisor:[5,16],
 basal:[8,12],move_cost:[5,15],crowd:[0,2],uptake:[84,120],age_cost:[40,260],division_cost:[64,240],division_threshold:[1800,2600],
 emission_units:[60,164],emission_cost_divisor:[64,200],chemistry_strength:[10,45],
 turnover_rate:[.008,.016],turnover_target:[50,66],birth_density:[3,8],
 pressure:[85,180],signal_diff:[6,20],signal_decay:[20,64],niche_strength:[15,90],
 affinity:[5,55],chemotaxis:[5,55],alignment_strength:[5,55],
 medium_lifetime:[48,180],long_lifetime:[128,420],memory_percent:[40,90]
};
function explorationPolicy(key,c,scope=null,global=false,mode='balanced'){
 const why=randomPolicy(key,c,scope,global);
 if(mode!=='balanced')return why;
 if(ordinarySwitches.has(key)||key==='controller_mode'||key==='medium_flow'||key==='donation')return 'Balanced · mechanism kept fixed';
 if(key==='turnover_rate'&&!c.turnover_rate)return 'Balanced · starvation lifecycle kept fixed';
 if(key==='immigration_period'&&!c.immigration_period)return 'Balanced · closed population kept fixed';
 if(key==='max_age'&&!c.max_age)return 'Balanced · unlimited age kept fixed';
 if(key==='birth_density'&&!c.birth_density)return 'Balanced · unrestricted birth density kept fixed';
 if(['niche_strength','affinity','chemotaxis','alignment_strength','flow_relax_percent'].includes(key)&&!c[key])return 'Balanced · disabled force kept fixed';
 return why;
}
function balancedSample(key,c,r){
 if(key==='supply')return r()<.12?0:span(30,90,r);
 if(key==='source_count'){const n=automaticSources(c.grid);return chooseOne([0,Math.max(1,Math.round(n*.65)),n,Math.min(48,Math.round(n*1.35))],r);}
 if(key==='source_radius'){const count=c.source_count||automaticSources(c.grid);return span(.12,.23,r)*c.grid/Math.sqrt(count);}
 if(key==='pulse_period')return r()<.65?0:span(1400,4200,r);
 if(key==='max_age')return span(4000,14000,r);
 if(key==='immigration_period')return span(192,1000,r);
 if(key==='pressure'&&!c.developmental_lifecycle)return span(0,45,r);
 if(key==='turnover_rate')return span(.008,.016,r);
 if(key==='quorum_eta_percent')return c.quorum_eta_percent===100?100:span(110,140,r);
 if(balancedRanges[key])return span(...balancedRanges[key],r);
 return samplers[key](c,r);
}
function randomize(c,catalog,categoryId=null,schema={},next=entropy,mode='balanced'){
 const out={...c},picks={},sampled=[],skipped={},balanced=mode!=='broad';let supportAdjusted=false;
 // Select controlling modes before dependent parameters. Never alter another
 // category or silently remove custom cohort proportions on a population draw.
 const order=['resource_mode','supply','ambient','controller_mode','turnover_rate','energy_gated_turnover','population_pi','resource_thermostat','immigration_period','mutation_budget','quorum_metabolism','corpse_field','donation','medium_flow','flow_relax_percent'];
 function sample(key,scope=categoryId){
  const global=categoryId===null;const why=explorationPolicy(key,out,scope,global,balanced?'balanced':'broad');
  // Dependent values must agree with the randomly selected mode. This is
  // category-local, and no other category is rewritten as a side effect.
  let forced;
  if(scope==='population'&&key==='immigration_period'&&(out.turnover_rate||out.controller_mode===1||out.target_mode>=2))forced=0;
  if(global&&['population_pi','resource_thermostat'].includes(key)&&(!out.native_fields||!out.turnover_rate))forced=0;
  if(scope==='metabolism'&&key==='donation'&&out.corpse_field)forced=0;
  if(scope==='metabolism'&&key==='quorum_eta_percent'&&(out.quorum_metabolism&&(out.food_particles||out.predation)||global&&!out.turnover_rate))forced=100;
  if(scope==='fields'&&key==='flow_relax_percent'&&out.medium_flow!==2)forced=0;
  if(forced!==undefined){if(out[key]!==forced){out[key]=forced;sampled.push(key);}else skipped[key]=why;return;}
  if(!why.startsWith('Randomized')||!schema[key]){skipped[key]=why;return;}
  const [type,lo,hi]=schema[key];let value;
  if(balanced)value=balancedSample(key,out,next);
  else if(scope==='population'&&key==='turnover_rate'&&(global||!requiresTurnover(out)))value=occasionallyOff(.006,.022,next);
  else value=samplers[key](out,next);
  value=Math.max(lo,Math.min(hi,type==='int'?Math.round(value):Math.round(value*1000000)/1000000));
  // Avoid the invalid interval (-1,0) for mutation budget. Preserve a legal
  // conservative energy cap even if the category has switched other options.
  out[key]=value;sampled.push(key);
 }
 // Choose the lifecycle before its dependent resource and population feedback.
 const categories=categoryId===null?[...catalog.categories.filter(k=>k.id==='population'),...catalog.categories.filter(k=>k.id!=='population')]:catalog.categories;
 for(const k of categories){
  if(categoryId!==null?k.id!==categoryId:k.independent||k.id==='genomes')continue;
  if(k.id==='genomes'){
   const eligible=k.profiles.filter(p=>p.randomizable&&p.values.founder_mode===0&&p.values.genome_groups<=c.initial&&(p.values.genome_groups>0||c.target_mode<2&&privateFits(c))&&!(p.values.genome_groups&&c.controller_mode===1&&c.immigration_period)&&(c.target_mode<2||(p.values.genome_groups>0&&(c.target_mode!==2||p.values.genome_groups>c.slot))));
   if(eligible.length){const p=chooseOne(eligible,next);const v=resolve(p,c.grid);out.genome_groups=v.genome_groups;out.founder_mode=v.founder_mode;delete out.cohort_percent;picks[k.id]=p.name;sampled.push('genome_groups');if(c.founder_mode!==out.founder_mode)sampled.push('founder_mode');}
   for(const key of ['initial_weight_percent','founder_memory_percent'])sample(key);continue;
  }
  const keys=[...order.filter(x=>k.keys.includes(x)),...k.keys.filter(x=>!order.includes(x))];
  for(const key of keys)sample(key,k.id);
    picks[k.id]=k.name;
 }
 // Coupled resource screening happens only in the energy category or a global
 // draw. Do not modify a manually selected hostile landscape from a different
 // category. This is not a constraint on user-entered values or named presets.
 if(balanced&&(categoryId===null||categoryId==='energy')&&schema.ambient){
  const e=survivability(out),targetSupport=1.12;
  const required=Math.ceil(targetSupport*e.upkeep*e.population/Math.max(1,out.grid*out.grid)/.75-e.patches);
  const nextAmbient=bounded(Math.max(out.ambient,required),schema.ambient[1],schema.ambient[2]);
  if(nextAmbient>out.ambient){out.ambient=nextAmbient;supportAdjusted=true;if(!sampled.includes('ambient'))sampled.push('ambient');}
 }
 return {config:out,picks,sampled,skipped,supportAdjusted};
}
function resetValues(c,catalog,baseline,categoryId=null){
 const out={...c};for(const k of catalog.categories){if(categoryId!==null?k.id!==categoryId:k.independent)continue;
  if(k.id==='genomes'){const required=c.target_mode===2?c.slot+1:c.target_mode===3?1:0;out.genome_groups=Math.min(c.initial,64,Math.max(required,baseline.genome_groups));out.founder_mode=0;delete out.cohort_percent;continue;}
  const first=['resource_mode','supply','ambient','donation'];for(const key of [...first.filter(x=>k.keys.includes(x)),...k.keys.filter(x=>!first.includes(x))]){
   if(policy(key,out)!=='Randomized'||!Object.hasOwn(baseline,key))continue;const value=baseline[key];
   if(key==='turnover_rate'&&Boolean(value)!==Boolean(c.turnover_rate))continue;
   if(key==='medium_flow'&&c.flow_relax_percent&&value!==2)continue;
   if(key==='coarse_diffusion_divisor'&&value===0)continue;
   out[key]=value;
  }
 }return out;
}
const api={resolve,patch,scenario,match,randomize,entropy,protectedKeys,policy,randomPolicy,explorationPolicy,survivability,averagePatchSupply,samplers,resetValues};if(typeof module!=='undefined')module.exports=api;else root.FlutterEnvironments=api;
})(typeof globalThis!=='undefined'?globalThis:this);
