"""Chromium with mock manager. UI workflow, not GPU timings."""
import os,sys,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser_fixture import html_fixture
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));import launch
base=launch.DEFAULT|launch.REFERENCE_TEMPLATE
meta={'version':'0.28','environments':launch.catalog(),'schema':{k:[v[0].__name__,*v[1:]] for k,v in launch.SCHEMA.items()},'presets':[{'name':n,'description':d,'config':launch.DEFAULT|v,'primary':i<6} for i,(n,d,v) in enumerate(launch.PRESETS)],'initial':base,'defaults':launch.DEFAULT,'adapters':{'0':'Mock GPU'},'token':'mock'}
report={'ticks':100,'wall_ticks_per_second':1234.5,'gpu_buffer_bytes':10000000,'gpu_staging_bytes_allocated':3000000,'gpu_cell_layout':'compact-H16','live_readback_latency_ms_p50_p95_p99':[1,2,3],'analytical_readback_latency_ms_p50_p95_p99':[4,5,6],'counts':[100,2,4,0],'cpu_wall_stage_seconds':{'queue_backpressure':0.02},'gpu_profile':[{'adapter_index':0,'profile':{'adapter':'Mock GPU','requested':True,'enabled':True,'passes':{'propose':{'samples':32,'mean_ms':1.234,'p50_ms':1.1,'p95_ms':1.5}}}}]}
stub='<script>window.requests=[];window.report='+json.dumps(report)+';window.fetch=async(path,opt)=>{if(opt?.body)requests.push([path,JSON.parse(opt.body)]);return {ok:true,json:async()=>path==="/api/meta"?'+json.dumps(meta)+':path==="/api/checkpoints"||path==="/api/universe/searches"?[]:path.startsWith("/api/performance")?{run:"mock",report:window.report}:{phase:"idle",message:"Ready",run:null,has_frame:false}}}</script>'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('FLUTTER_CHROMIUM','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True);page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html_fixture(root).replace('<script>',stub+'<script>',1),wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#c_seed') && !document.querySelector('#start').disabled")
 page.locator('[data-tab="performancePanel"]').click();page.locator('#memoryStats').evaluate('e=>e.closest("details").open=true');assert '296 B' in page.locator('#memoryStats').inner_text();assert 'Pending setup' in page.locator('#perfScope').inner_text()
 # Report rendering and raw export. This is a mock native report.
 page.evaluate("()=>{run='mock';currentStatus={config:form(),phase:'completed'};return refreshPerformance();}")
 assert 'propose' in page.locator('#nativePasses').inner_text();assert '1.234 ms' in page.locator('#nativePasses').inner_text();assert '10.00 MB' in page.locator('#nativePerfStats').inner_text()
 with page.expect_download() as d:page.click('#downloadPerformance')
 assert json.loads(Path(d.value.path()).read_text())==report
 with page.expect_download() as d:page.click('#benchmarkExport')
 assert json.loads(Path(d.value.path()).read_text())==base
 summary={'all_complete':True,'all_sample_hashes_match':True,'groups':{'baseline/headless':{'completed':3,'planned':3,'exact_sample_match':True,'median_ticks_per_second':1000,'relative_to_same_mode_baseline':1,'gpu_buffer_bytes':12345}}}
 page.locator('#benchmarkSummary').set_input_files({'name':'summary.json','mimeType':'application/json','buffer':json.dumps(summary).encode()});page.wait_for_function("document.querySelector('#benchmarkResults').innerText.includes('baseline/headless')");assert 'MATCH' in page.locator('#benchmarkResults').inner_text()
 page.evaluate("()=>{busy=true;run='mock';resetBrowserPerf();browserPerf.live_packets=5;browserPerf.live_bytes=10000;browserPerf.live_decode_ingest_ms=20;drawBrowserPerf();document.querySelector('#refreshAnalysis').disabled=false;}")
 assert page.evaluate('()=>{resetBrowserPerf();for(let i=0;i<600;i++)noteRedraw(i*16);return redrawIntervals()}')==[16,16,16]
 page.evaluate("()=>{resetBrowserPerf();browserPerf.live_packets=5;browserPerf.live_bytes=10000;browserPerf.live_decode_ingest_ms=20;drawBrowserPerf()}")
 assert '4.00 ms' in page.locator('#browserPerfStats').inner_text()
 with page.expect_download() as d:page.click('#downloadBrowserPerf')
 assert json.loads(Path(d.value.path()).read_text())['live_packets']==5
 page.evaluate("()=>{busy=true;run='mock';$('refreshAnalysis').disabled=false;}");page.evaluate("showTab('morphPanel')");page.click('#refreshAnalysis');page.wait_for_function("requests.some(([p,c])=>p==='/api/analysis'&&c.run==='mock')");page.evaluate("()=>{busy=false;showTab('performancePanel')}")
 assert page.locator('#analysisPolicy').input_value()=='manual';assert not page.locator('#saveDiagnostics').is_checked();page.check('#saveDiagnostics');page.check('#profileNext');page.fill('#profileStartTick','5000');page.select_option('#analysisPolicy','sparse');page.click('#start');page.wait_for_function("requests.some(([p,c])=>p==='/api/start'&&c.gpu_profile===true&&c.save_diagnostics===true&&c.profile_start_tick===5000&&c.analysis_policy==='sparse')");assert not errors,errors;b.close()
print('PASS: memory diagnostics, report fetch/render/export, benchmark configuration export, summary import, profile flag.')
