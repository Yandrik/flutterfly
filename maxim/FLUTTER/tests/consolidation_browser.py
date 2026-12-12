"""Exercise the actual manager, native shaders and browser, with disposable run data."""
import json, os, sys, tempfile, threading
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import launch

def main():
    with tempfile.TemporaryDirectory(dir=ROOT/'target') as tmp, sync_playwright() as pw:
        engine=str(ROOT/'target/release/flutter-wgpu.exe')
        found=launch.parse_adapters(launch.subprocess.check_output([engine,'--list-adapters'],text=True))
        m=launch.Manager(engine,found,launch.REFERENCE_TEMPLATE,Path(tmp))
        server=launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler)
        server.manager=m
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            browser=pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM'),headless=True)
            page=browser.new_page(viewport={'width':1366,'height':768})
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            def wait(js):
                page.wait_for_function(js,timeout=18000)
            wait("!!meta && !$('start').disabled")
            page.select_option('#model','developmental')
            page.click('#start')
            wait("last?.model==='developmental' && last.tick>0 && panels.length>0")
            page.click('#pause')
            wait("currentStatus.phase==='paused'")
            page.click('#pause')
            wait("currentStatus.phase==='running'")
            page.click('#stop')
            wait("currentStatus.phase==='stopped'")
            genome=m.out/'genome.json'
            page.set_input_files('#nativeGenome',str(genome))
            page.fill('#nativeTicks','128')
            page.check('#nativeSave')
            page.click('#start')
            wait("currentStatus.phase==='completed' && last?.tick===128")
            assert (m.out/'world.flf').exists()
            wait("nativeRuns.length===1")
            page.select_option('#nativeSaves',m.out.parent.name)
            page.fill('#nativeTicks','256')
            page.click('#start')
            wait("currentStatus.phase==='completed' && last?.tick===256")
            assert page.evaluate("last.worlds[0].state_hash")==next(json.loads(line)['hash'] for line in (m.out/'metrics.jsonl').read_text().splitlines() if json.loads(line)['tick']==256)
            page.set_viewport_size({'width':1920,'height':1080})
            page.select_option('#model','evolutionary')
            page.evaluate("apply({...form(),genome_groups:4,controller_mode:1,immigration_period:0,cohort_percent:[10,20,30,40],ticks:160,every:80,perturb:'none'})")
            page.check('#saveCheckpoint',force=True) if page.is_visible('#saveCheckpoint') else page.evaluate("$('saveCheckpoint').checked=true")
            page.click('#start')
            wait("currentStatus.phase==='completed' && last?.tick===160 && last.control_matches_twin")
            assert (m.out.parent/'world.flcp').exists()
            page.evaluate("refreshCheckpoints()")
            page.evaluate("document.getElementById('checkpointSelect').selectedIndex=1")
            page.evaluate("apply({...form(),ticks:240,perturb:'position',intervention_tick:180,target_mode:1,delta:0.01})")
            page.evaluate("runFromCheckpoint(true)")
            wait("currentStatus.phase==='completed' && last?.tick===240 && last.control_matches_twin && last.intervention.status==='applied'")
            assert not errors,errors
            print("Native rendering, pause/resume, genome import, FLF save, model switch and A/C bank run passed")
        except Exception:
            print(m.status().get('phase'),m.status().get('error_log'),errors,page.locator('#error').text_content(),page.locator('#status').text_content())
            raise
        finally:
            m.stop()
            server.shutdown()
            server.server_close()
if __name__=='__main__':main()
