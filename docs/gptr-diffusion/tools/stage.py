"""Preview or copy the SDLC scaffold and this dossier into an existing local GPT-R worktree.
No git, shell, model import, download or overwrite. Python 3.10+.
"""
import argparse, hashlib, json, os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=Path('docs/gptr-diffusion')
def checked(root,name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts or not p.parts: raise SystemExit('Invalid relative path '+name)
    q=root
    for part in p.parts:
        q=q/part
        if q.is_symlink(): raise SystemExit('Refusing symlink '+str(q))
        if q!=root/p and q.exists() and not q.is_dir(): raise SystemExit('Invalid parent '+str(q))
    return q
def normalized(p):
    return p.read_bytes().replace(b'\r\n',b'\n')
def sha(b):
    return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdlc',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--apply',action='store_true',help='write new files only, after checking all collisions')
    p.add_argument('--hook',choices=['python3','py -3','python'],default='py -3' if os.name=='nt' else 'python3')
    a=p.parse_args()
    s=a.sdlc.resolve(strict=True);g=a.model.resolve(strict=True)
    if not s.is_dir() or not g.is_dir() or s==g or s in g.parents or g in s.parents:
        raise SystemExit('Use two distinct independent local directories')
    if (g/DOCS).resolve()==ROOT:raise SystemExit('Run the external copy from the unpacked kit')
    spec=json.loads((ROOT/'templates/baseline.json').read_text(encoding='utf-8'))
    plan={};problems=[]
    def add(name,b):
        t=checked(g,name)
        if t in plan:raise SystemExit('Duplicate target '+name)
        if t.exists():
            if not t.is_file() or t.read_bytes().replace(b'\r\n',b'\n')!=b.replace(b'\r\n',b'\n'):problems.append('Conflict '+name)
        else:plan[t]=b
    for repo,base in [('sdlc',s),('build-hybrid-llama',g)]:
        data=spec[repo]
        print('Reference',repo,data['sha'])
        for name,digest in data['lf_sha256'].items():
            orig=checked(base,name)
            if not orig.is_file() or sha(normalized(orig))!=digest:
                problems.append('Missing or changed baseline '+repo+'/'+name)
                continue
            if base==g:continue
            b=normalized(orig)
            if name=='.github/workflows/ci.yml':
                # This workflow is for the pure-stdlib starter. S01 will adapt it explicitly.
                name=(DOCS/'templates/ci-starter.yml.txt').as_posix()
            if name=='.claude/settings.json':
                b=b.replace(b'py -3 .claude/',a.hook.encode('ascii')+b' .claude/')
                json.loads(b)
            add(name,b)
    listing=(ROOT/'SHA256SUMS').read_text(encoding='utf-8')
    for line in listing.splitlines():
        h,name=line.split('  ',1)
        b=checked(ROOT,name).read_bytes()
        if sha(b)!=h: problems.append('Changed bundle '+name)
        add((DOCS/name).as_posix(),b)
    add((DOCS/'SHA256SUMS').as_posix(),listing.encode('utf-8'))
    for t in sorted(plan):print('+',t.relative_to(g))
    print('New files',len(plan),'Claude hook launcher',a.hook)
    if problems:raise SystemExit('\n'.join(problems)+'\nNothing written. Review differences manually.')
    if not a.apply:
        print('PREVIEW ONLY. Review agent settings and paths. Use --apply to create these files.')
        return
    for t,b in sorted(plan.items()):
        t.parent.mkdir(parents=True,exist_ok=True)
        with t.open('xb') as f:f.write(b)
        if t==g/'tools/ci-annotate.sh': t.chmod(t.stat().st_mode|0o111)
    print('Applied. No commits, dependency installation, training or CI activation. Next: S00, S01.')
if __name__=='__main__':main()
