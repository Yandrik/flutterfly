/* Exercise the exact browser randomizer with both entropy and injected edge draws. */
const assert=require('node:assert/strict'),E=require('../web/environments.js');
const {catalog,configs,schema}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
let state=1234567;const deterministic=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;};
const rows=[];for(const base of configs){let c=base;const seen=new Set();for(let i=0;i<120;i++){
 const next=i===0?()=>0:i===1?()=>.999999:deterministic;
 const r=E.randomize(c,catalog,null,schema,next);
 for(const k of [...E.protectedKeys.filter(k=>k!=='turnover_rate'),'grid','initial','capacity','seed','experiment_mode','perturb','weight_index','target_mode','slot','ticks','every'])assert.deepEqual(r.config[k],c[k],k);
 assert.equal(Boolean(r.config.turnover_rate),Boolean(c.turnover_rate));assert(!('genomes' in r.picks));assert.equal(c.niche_strength===0&&r.config.niche_strength!==0,false);
 c=r.config;rows.push(c);seen.add(JSON.stringify(c));
 }assert(seen.size>100);for(const cat of catalog.categories){const r=E.randomize(base,catalog,cat.id,schema,deterministic);for(const key of Object.keys(base))if(!cat.keys.includes(key)&&key!=='cohort_percent')assert.deepEqual(r.config[key],base[key],key);rows.push(r.config);}}
assert.notDeepEqual(E.randomize(configs[0],catalog,null,schema),E.randomize(configs[0],catalog,null,schema));
process.stdout.write(JSON.stringify(rows));
