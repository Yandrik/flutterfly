"""Disposable Git repository: scoped archive/untrack and dirty-file protection."""
import hashlib,json,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'));import repo_cleanup as cleanup
class Test(unittest.TestCase):
 def test_scope_and_backup(self):
  with tempfile.TemporaryDirectory() as td:
   t=Path(td);repo=t/'repo';r=repo/'maxim/FLUTTER';d=r/'docs';d.mkdir(parents=True);(repo/'yannik').mkdir();(repo/'yannik/keep.txt').write_text('peer');(r/'runs').mkdir();(r/'runs/old.log').write_text('runtime');(d/'old.md').write_text('old');(d/'dirty.md').write_text('old');(d/'keep.md').write_text('keep');(r/'.gitignore').write_text('');m={'archive':[dict(path='docs/'+n+'.md',sha256=hashlib.sha256(b'old').hexdigest()) for n in ('old','dirty')]};(d/'cleanup_manifest.json').write_text(json.dumps(m))
   def g(*a):return subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
   g('init','-q');g('add','.');g('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','baseline');(r/'.gitignore').write_text('/runs/\n/docs/evidence/local.png\n');(d/'dirty.md').write_text('unique local changes');(d/'evidence').mkdir();local=d/'evidence/local.png';local.write_bytes(b'old');m['archive'].append(dict(path='docs/evidence/local.png',sha256=hashlib.sha256(b'old').hexdigest()));(d/'cleanup_manifest.json').write_text(json.dumps(m))
   plan=cleanup.plan(r);self.assertNotIn('maxim/FLUTTER/docs/evidence/local.png',[x[0] for x in plan[1]]);self.assertIn(['maxim/FLUTTER/docs/evidence/local.png','untracked local file; preserve'],plan[3])
   cleanup.main([],r);self.assertTrue((d/'old.md').exists());self.assertEqual(g('diff','--cached','--name-only'),'')
   backup=t/'backup.zip';cleanup.main(['--apply','--backup',str(backup)],r)
   self.assertFalse((d/'old.md').exists());self.assertTrue((r/'runs/old.log').exists());self.assertTrue(local.exists());self.assertEqual(local.read_bytes(),b'old');self.assertEqual((d/'dirty.md').read_text(),'unique local changes');self.assertEqual((repo/'yannik/keep.txt').read_text(),'peer');self.assertEqual(g('diff','--cached','--name-status').splitlines(),['D\tmaxim/FLUTTER/docs/old.md','D\tmaxim/FLUTTER/runs/old.log'])
   with zipfile.ZipFile(backup) as z:self.assertEqual(z.read('maxim/FLUTTER/docs/old.md'),b'old');self.assertIsNone(z.testzip())
if __name__=='__main__':unittest.main(verbosity=2)
