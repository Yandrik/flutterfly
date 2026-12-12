"""Optional real Chromium UI smoke on a mock engine manager; no GPU run.
Usage: python tests/environment_browser.py (requires Playwright and Chromium).
"""
import sys, tempfile, os, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import launch
from playwright.sync_api import sync_playwright

def main():
    with tempfile.TemporaryDirectory() as folder:
        m=launch.Manager('not-executed',{0:('DiscreteGpu','Vulkan','Mock GPU')},launch.REFERENCE_TEMPLATE.copy(),Path(folder))
        if True:
            with sync_playwright() as p:
                executable=os.environ.get('FLUTTER_CHROMIUM')
                browser=p.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox'])
                page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                # Run the shipped scripts against a fixture; no HTTP or GPU dependency.
                meta={'version':'0.20.0','schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|v} for n,d,v in launch.PRESETS],'initial':m.initial,'defaults':launch.DEFAULT,'adapters':{0:'Mock GPU'},'token':'test','architecture':{'parameters':642,'hidden':8,'supported_hidden':[8,16,32,64],'inputs':51,'outputs':18,'channels':16,'ecological_genes':4},'environments':launch.catalog()}
                fixture={'/api/meta':meta,'/api/checkpoints':[],'/api/universe/searches':[],'/api/status':m.status(),'/api/universe':m.universe_status()}
                html=(ROOT/'web/index.html').read_text(encoding='utf8')
                html=html.replace('<link rel="stylesheet" href="/style.css">','<style>'+(ROOT/'web/style.css').read_text(encoding='utf8')+'</style>')
                html=html.replace('<script src="/morphology.js" defer>', '<script>window.fetch=async(path)=>new Response(JSON.stringify(('+json.dumps(fixture)+')[path]||{}),{status:200,headers:{"Content-Type":"application/json"}});</script><script src="/morphology.js" defer>')
                for name in ('morphology.js','optics.js','environments.js','app.js'):
                    html=html.replace(f'<script src="/{name}" defer></script>','<script>'+(ROOT/'web'/name).read_text(encoding='utf8')+'</script>')
                page.set_content(html)
                page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
                assert page.locator('#environmentPreset').input_value()=='Reference ecology',page.locator('#error').inner_text()
                base=page.evaluate('form()');assert base==launch.REFERENCE_TEMPLATE
                page.locator('#environmentPreset').select_option('Peer-scale oases');c=page.evaluate('form()');assert c['source_count']==6 and c['medium_flow']==2 and c['seed']==base['seed']
                page.locator('#environmentProfile_energy').select_option('Uniform bath');c=page.evaluate('form()');assert c['supply']==0 and c['ambient']==5 and c['medium_flow']==2
                page.locator('#reset_energy').click();c=page.evaluate('form()');assert c['supply']==base['supply'] and c['medium_flow']==2
                page.locator('#resetEnvironment').click();assert page.evaluate('form()')==base
                page.locator('#randomizeEnvironment').click();a=page.evaluate('form()');assert a!=base;assert all(a[k]==base[k] for k in ('grid','capacity','initial','seed','ticks','every','perturb','weight_index','hidden_size'))
                launch.validate(a,m.found)
                page.locator('#undoEnvironment').click();assert page.evaluate('form()')==base
                page.locator('#restartShuffle').click();page.locator('#randomizeEnvironment').click();assert page.evaluate('form()')==a
                # Repeated clicks visit new profiles rather than bouncing between two.
                names=set()
                page.locator('#restartShuffle').click()
                for _ in range(7):
                    page.locator('#shuffle_energy').click();names.add(page.locator('#environmentProfile_energy').input_value())
                assert len(names)==7,names
                page.locator('#varyEnvironment').check()
                for _ in range(8):
                    page.locator('#randomizeEnvironment').click();launch.validate(page.evaluate('form()'),m.found)
                page.locator('#varyEnvironment').uncheck()
                page.locator('#environmentProfile_genomes').select_option('4 genomes · 1/4 each');c=page.evaluate('form()');assert c['genome_groups']==4 and c['founder_mode']==0
                page.locator('#freezeGenomes').click();c=page.evaluate('form()');assert c['controller_mode']==1 and c['immigration_period']==0
                page.locator('#randomizeEnvironment').click();c=page.evaluate('form()');assert c['genome_groups']==4 and c['controller_mode']==1 and c['immigration_period']==0
                page.locator('#reset_genomes').click();assert page.evaluate('form().genome_groups')==0
                page.locator('#evolveGenomes').click();assert page.evaluate('form().controller_mode')==0
                page.locator('#restartShuffle').click()
                page.locator('#resetEnvironment').click()
                page.locator('#worldSetup > summary').click()
                page.locator('#worldExample').select_option('Peer density 256');c=page.evaluate('form()');assert (c['grid'],c['initial'],c['capacity'])==(256,45000,80000)
                page.locator('#environmentPreset').select_option('Peer-scale oases');assert page.evaluate('form().source_radius')==22
                page.locator('#resetEnvironment').click();page.locator('#resetWorld').click();assert page.evaluate('form()')==base
                page.locator('#shuffleWorld').click();c=page.evaluate('form()');assert c['capacity']<=20000 and c['seed']==base['seed']
                page.locator('#resetWorld').click();page.locator('#environmentSeed').fill('-1');page.locator('#randomizeEnvironment').click();assert 'Shuffle seed must' in page.locator('#error').inner_text();assert page.evaluate('form()')==base
                page.locator('#environmentSeed').fill('701');page.locator('#resetEnvironment').click()
                assert page.locator('#color').input_value()=='lineage'
                before=page.evaluate('form()')
                page.locator('#renderStyle').select_option('peer')
                assert page.locator('#color').is_disabled() and page.locator('#glyph').is_disabled()
                assert page.evaluate('form()')==before
                page.locator('#renderStyle').select_option('flutter')
                assert not page.locator('#color').is_disabled() and page.locator('#color').input_value()=='lineage'
                assert page.evaluate('neuralColor({hidden:[0,0,0,0,0,0,0,0]})')==[.42,.42,.42]
                assert len(set(page.evaluate('neuralColor({hidden:[1000,0,0,0,0,0,0,0]})')))>1
                for name,cohesion in [('Reference · single genome',90),('Reference · no custom cohesion',0)]:
                    idx=next(i for i,p in enumerate(meta['presets']) if p['name']==name)
                    page.locator('#preset').select_option(str(idx));c=page.evaluate('form()')
                    assert c['genome_groups']==1 and c['controller_mode']==1 and c['niche_strength']==cohesion
                    assert c['ambient']==6 and c['supply']==0 and c['immigration_period']==0
                    launch.validate(c,m.found)
                assert page.locator('#error').inner_text()==''
                assert not errors,errors
                if os.environ.get('FLUTTER_TEST_SCREENSHOT'):page.screenshot(path=os.environ['FLUTTER_TEST_SCREENSHOT'],full_page=True)
                browser.close()
    print('PASS: real Chromium, mock manager; profiles, shuffle cycles, numeric variation, sequence restart, genome allocation, frozen inheritance, resets, undo and founder default.')
if __name__=='__main__':main()
