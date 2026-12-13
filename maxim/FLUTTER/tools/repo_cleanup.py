"""Scoped, reversible repository cleanup. Dry run by default; never push or rewrite history."""
import argparse,hashlib,json,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def git(root,*args,check=True):
    p=subprocess.run(['git','--literal-pathspecs','-C',str(root),*args],capture_output=True,check=check)
    return p

def names(result):return [n.decode('utf-8','surrogateescape') for n in result.stdout.split(b'\0') if n]
def digest(b):return hashlib.sha256(b).hexdigest()

def plan(root):
    repo=Path(git(root,'rev-parse','--show-toplevel').stdout.decode().strip()).resolve()
    prefix=root.resolve().relative_to(repo).as_posix();scope='.' if prefix=='.' else prefix
    tracked=set(names(git(repo,'ls-files','-z','--',scope)))
    ignored=set(names(git(repo,'ls-files','-ci','--exclude-standard','-z','--',scope)))
    manifest=json.loads((root/'docs/cleanup_manifest.json').read_text(encoding='utf8'))
    remove=[];untrack=[];skipped=[];absent=[]
    def dirty(path):
        return git(repo,'diff','--cached','--quiet','--',path,check=False).returncode!=0
    def to_repo(p):return (root/p).relative_to(repo).as_posix()
    def index_bytes(path):return git(repo,'show',':'+path).stdout
    for item in manifest['archive']:
        rel=Path(item['path'])
        if rel.is_absolute() or '..' in rel.parts or rel.parts[0]!='docs':raise ValueError('Unsafe cleanup manifest')
        f=root/rel;path=to_repo(rel)
        if f.is_symlink() or not f.resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe cleanup path')
        if path not in tracked:
            if f.exists():skipped.append([path,'untracked local file; preserve']);continue
            absent.append(path);continue
        if path in tracked and dirty(path):skipped.append([path,'already staged']);continue
        if f.is_file():data=f.read_bytes()
        elif path in tracked:data=index_bytes(path)
        else:absent.append(path);continue
        if digest(data)!=item['sha256'] or (path in tracked and digest(index_bytes(path))!=item['sha256']):skipped.append([path,'content differs from archived baseline']);continue
        remove.append((path,f,data,path in tracked))
    removing={r[0] for r in remove}
    for path in sorted(ignored-removing):
        f=repo/path
        if f.is_symlink() or not f.resolve().is_relative_to(root.resolve()):skipped.append([path,'unsafe path']);continue
        if dirty(path) or git(repo,'diff','--quiet','--',path,check=False).returncode!=0 or not f.exists():skipped.append([path,'modified, staged or absent; inspect manually']);continue
        untrack.append(path)
    return repo,remove,untrack,skipped,absent

def main(argv=None,root=ROOT):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--apply',action='store_true');p.add_argument('--backup',type=Path,help='New ZIP outside the repository, required with --apply');a=p.parse_args(argv)
    root=root.resolve();repo,remove,untrack,skipped,absent=plan(root)
    print(json.dumps(dict(repository=str(repo),project=str(root),archive_and_remove=[x[0] for x in remove],untrack_keep_local=untrack,skipped=skipped,already_absent=absent),indent=2))
    if not a.apply:return
    if not a.backup:p.error('--apply requires --backup outside the repository')
    backup=a.backup.expanduser().resolve()
    if backup.is_relative_to(repo) or backup.exists():p.error('Backup must be a new file outside the repository')
    backup.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as z:
        for path,_,data,_ in remove:z.writestr(path,data)
        z.writestr('cleanup-plan.json',json.dumps({'archive':[r[0] for r in remove],'untrack':untrack,'skipped':skipped},indent=2))
    with zipfile.ZipFile(backup) as z:
        if z.testzip() is not None:raise RuntimeError('Backup integrity failure')
    for path,f,data,tracked in remove:
        # Recheck the file immediately before deleting; never overwrite local edits.
        if f.exists() and digest(f.read_bytes())!=digest(data):print('Changed during cleanup, skipped:',path);continue
        if tracked and (git(repo,'diff','--cached','--quiet','--',path,check=False).returncode!=0 or digest(git(repo,'show',':'+path).stdout)!=digest(data)):print('Index changed, skipped:',path);continue
        if tracked and f.exists():git(repo,'rm','--',path)
        elif tracked:git(repo,'add','-u','--',path)
        elif f.exists():f.unlink()
    for path in untrack:
        # No -f. Git refuses unexpected differences.
        git(repo,'rm','--cached','--',path)
    print('Backup:',backup,'\nReview staged deletions with git diff --cached --name-status. No commit or push performed.')
if __name__=='__main__':main()
