"""Exercise the actual category buttons and form values, not just JS helpers."""
import json,os,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import launch
from config import PEER_DEVELOPMENT,ENERGY_SELECTION
base=PEER_DEVELOPMENT.copy()
meta=dict(version='0.39',environments=launch.catalog(),schema={k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},presets=[dict(name=n,description=d,config=launch.DEFAULT|v,primary=i<len(launch.ACTIVE_PRESETS)) for i,(n,d,v) in enumerate(launch.PRESETS)],initial=base,defaults=launch.DEFAULT,adapters={'0':'Mock GPU'},token='mock')
stub='<script>window.fetch=async(path,opt)=>({ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:{phase:"idle",message:"Ready",run:null,has_frame:false}})</script>'
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    page=browser.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(html_fixture(ROOT).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
    page.evaluate("()=>{for(const id of ['configurationFold','environmentSetup'])document.getElementById(id).open=true;document.querySelector('#category_population details.environment-exact').open=true;$('randomizationMode').value='broad';$('randomizationMode').dispatchEvent(new Event('change'));}")
    before=page.evaluate('form()');page.locator('#shuffle_population').click();first=page.evaluate('form()');assert first!=before
    # Multiple fresh draws ensure that the controls actually show new values.
    result=page.evaluate('''()=>{let changed=new Set(),modes=new Set(),rows=[];for(let i=0;i<16;i++){const a=form();$('shuffle_population').click();const b=form();for(const k of Object.keys(b))if(b[k]!==a[k])changed.add(k);modes.add(b.controller_mode);rows.push(b);}return {changed:[...changed],modes:[...modes],rows,tag:$('c_mutation_rate').closest('label').querySelector('.random-policy').textContent,legacy:$('c_developmental_lifecycle').closest('label').querySelector('.random-policy').textContent}}''')
    assert {'controller_mode','mutation_budget','mutation_rate','mutation_step','trait_mutation','daughter_noise','birth_density','turnover_rate','turnover_target'}.issubset(result['changed']),result['changed']
    assert set(result['modes'])=={0,1};assert 'Randomized' in result['tag'];assert 'Advanced' in result['legacy']
    for c in result['rows']:launch.validate(c,{0:('DiscreteGpu','Vulkan','Mock GPU')})
    # Undo restores all touched category settings; genome and seed protection.
    a=page.evaluate('form()');page.evaluate("$('shuffle_population').click();$('undoEnvironment').click()")
    assert page.evaluate('form()')==a
    # Static/zero-supply landscape still randomizes the stored hotspot fields.
    result2=page.evaluate('''()=>{const c={...form(),resource_mode:1,supply:0};apply(c);const rows=[];for(let i=0;i<12;i++){$('shuffle_energy').click();rows.push(form());}return rows}''')
    for key in ('source_count','source_radius','source_period','pulse_period','initial_nutrient','resource_decay'):
        assert len({c[key] for c in result2})>1,key
    # Global action preserves inherited settings and custom bank percentages.
    global_result=page.evaluate('''()=>{apply({...form(),controller_mode:1,immigration_period:0,genome_groups:4,cohort_percent:[10,20,30,40]});const a=form();$('randomizeEnvironment').click();return [a,form()]}''')
    a,b=global_result
    for k in ('genome_groups','controller_mode','cohort_percent','mutation_rate','mutation_budget','mutation_step','trait_mutation','daughter_noise','seed'):
        assert a[k]==b[k],k
    launch.validate(b,{0:('DiscreteGpu','Vulkan','Mock GPU')})
    assert not errors,errors
    browser.close()
print('PASS: actual Population randomization changes inherited settings, both normal inheritance modes, undo, static landscape stored values, global genome protection and per-field policy labels.')
