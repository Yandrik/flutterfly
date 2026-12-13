"""Native manager and browser integration, including binary/JSON equivalence."""
import argparse
import json
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch
import analysis_wire


def check_wire(packet, frame):
    decoded = analysis_wire.decode(packet)
    assert decoded['tick'] == frame['tick']
    assert len(decoded['worlds']) == len(frame['worlds'])
    for a, b in zip(decoded['worlds'], frame['worlds']):
        for key in ('population', 'births', 'deaths', 'immigrants', 'state_hash',
                    'density', 'resources', 'reserve', 'signals'):
            assert a[key] == b[key], key
        assert len(a['points']) == len(b['points'])
        for p, q in zip(a['points'], b['points']):
            for key in ('x','y','vx','vy','polarity'):
                fmt = '<2f' if key == 'polarity' else '<f'
                values = lambda obj: obj[key] if key == 'polarity' else [obj[key]]
                assert struct.pack(fmt,*values(p)) == struct.pack(fmt,*values(q))
            for key in ('energy','founder','cohort','genome_index','slot','born',
                        'age','generation','actions','hidden'):
                assert p[key] == q[key], key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',type=Path,default=ROOT/'target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--ticks',type=int,default=600)
    a = parser.parse_args()
    engine = str(a.engine.resolve(strict=True))
    found = launch.parse_adapters(launch.subprocess.check_output([engine,'--list-adapters'],text=True))
    raw = json.loads(a.config.read_text()) if a.config else launch.REFERENCE_TEMPLATE
    config = raw.get('config',raw) | dict(ticks=a.ticks, every=100, adapters='0,0,0')
    with tempfile.TemporaryDirectory(dir=ROOT/'target') as tmp, sync_playwright() as pw:
        m = launch.Manager(engine,found,config,Path(tmp))
        server = launch.ThreadingHTTPServer(('127.0.0.1',0),launch.Handler)
        server.manager = m
        threading.Thread(target=server.serve_forever,daemon=True).start()
        browser = pw.chromium.launch(executable_path=os.getenv('FLUTTER_CHROMIUM'),headless=True)
        page = browser.new_page(viewport={'width':1366,'height':768})
        errors = []
        page.on('pageerror',lambda e: errors.append(str(e)))
        try:
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            page.wait_for_function("!!meta && !$('start').disabled")
            page.evaluate("""cfg=>{
                apply(cfg);
                $('saveDiagnostics').checked=true;
                $('analysisPolicy').value='auto';
                window.framesMs=[];window.tasks=[];window.heaps=[];
                new PerformanceObserver(l=>tasks.push(...l.getEntries().map(e=>e.duration)))
                    .observe({type:'longtask'});
                const draw=paintLive; let before;
                paintLive=(...args)=>{
                    const count=browserPerf.redraws;
                    draw(...args);
                    if(browserPerf.redraws>count){
                        const t=performance.now();
                        if(before) framesMs.push(t-before);
                        before=t;heaps.push(performance.memory?.usedJSHeapSize);
                    }
                };
            }""", config)
            page.click('#start')
            page.wait_for_function("currentStatus.phase==='failed'||(currentStatus.phase==='completed' && last?.tick===form().ticks)",timeout=120000)
            assert m.status()['phase']=='completed',m.status()
            metrics = page.evaluate("""()=>({...browserPerfSnapshot(), framesMs, tasks,
                heapMax:Math.max(...heaps), renderer:panels[0].renderer.kind,
                hash:last.worlds[0].state_hash, tick:last.tick,
                typed:last.worlds[0].density instanceof Uint32Array})""")
            assert metrics['typed'] and metrics['analysis_packets'] and metrics['redraws']
            packet = m.stream.get(1)[1]
            frame = launch.read_frame(m.out)
            if frame is None:
                # The normal stream need not write JSON. Compare an independent
                # same-config file arm, with every requested scientific sample.
                out = Path(tmp)/'control'
                out.mkdir()
                cmd = launch.engine_args(engine,m.status()['config'],[0],out)
                launch.subprocess.run(cmd+['--final-only-files'],check=True,stdout=launch.subprocess.DEVNULL)
                frame = launch.read_frame(out)
            check_wire(packet,frame)
            assert metrics['hash'] == frame['worlds'][0]['state_hash']
            assert not errors, errors
            print(json.dumps(dict(browser=browser.version,metrics=metrics,
                native=json.loads((m.out/'performance.json').read_text()),
                wire_bytes=len(packet),wire_match=True,config=m.status()['config'])))
        finally:
            m.close()
            browser.close()
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    main()
