// v0.29 uses independent entropy. Repeatability is tested with injected draws.
const assert=require('node:assert/strict'),E=require('../web/environments.js');
const {catalog,config,schema}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
function sequence(seed,base){
  const next=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  let c={...base};
  return Array.from({length:80},()=>{
    const r=E.randomize(c,catalog,null,schema,next);
    c=r.config;
    for(const key of ['genome_groups','controller_mode','immigration_period','grid','seed','cohort_percent'])
      assert.deepEqual(c[key],base[key],key);
    assert.ok(!Object.hasOwn(r.picks,'genomes'));
    return r;
  });
}
for(const base of [config,{...config,genome_groups:1,controller_mode:1,immigration_period:0}]){
  const run=sequence(701,base);
  assert.deepEqual(run,sequence(701,base));
  assert.notDeepEqual(run,sequence(702,base));
}
console.log('PASS: injected draws reproduce current entropy randomization and preserve frozen allocation.');
