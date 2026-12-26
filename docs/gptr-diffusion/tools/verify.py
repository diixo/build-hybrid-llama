"""Offline consistency checks for the distributed snapshot, not for trained weights."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json, csv, re
R=Path(__file__).resolve().parents[1]
D=R/'research'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def lines(p):
    for line in p.read_text(encoding='utf-8').splitlines():yield json.loads(line)
def main():
    hashes=(R/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    touched=set()
    for line in hashes:
        h,k=line.split('  ',1)
        f=R/k
        require(f.resolve().is_relative_to(R) and k not in touched,'path '+k)
        require(f.is_file() and sha256(f.read_bytes()).hexdigest()==h,'invalid file '+k)
        touched.add(k)
    stats=read(D/'coverage.json')
    manifest=read(D/'search_manifest.json')
    seeds=read(D/'seeds.json')
    require(sha256((D/'seeds.json').read_bytes()).hexdigest()==manifest['seeds_sha256'],'seeds')
    index=list(lines(D/'arxiv_index.jsonl'))
    items={x['id']:x for x in index}
    require(len(index)==len(items)==stats['index'],'dedup')
    with (D/'arxiv_index.csv').open(encoding='utf-8-sig',newline='') as f:
        require([r['version'] for r in csv.DictReader(f)]==[r['version'] for r in index],'CSV')
    for i,r in items.items():
        require(re.fullmatch(re.escape(i)+r'v\d+',r['version']) and r['url']=='https://arxiv.org/abs/'+r['version'],'arXiv '+i)
        require('2015-01-01'<=r['published']<=stats['cutoff'],'date '+i)
    require(Counter(x['queue'] for x in index)==stats['queues'],'queues')
    for k,ids in seeds.items():require({i for i,x in items.items() if k in x['origins']}==set(ids),k)
    counted=set()
    for q in manifest['search']:
        k=q['key']; reported=stats['queries'][k];offset=0
        for pg in q['pages']:
            require(pg['start']==offset and pg['reported']==reported and pg['size']>0,k+' page')
            offset+=pg['size']
        ids={i for i,x in items.items() if k in x['origins']}
        require(q['complete'] and offset==reported==q['unique']==len(ids),k)
        counted.update(ids)
    require(len(counted)==stats['query_union'] and sum(stats['queries'].values())==stats['raw'],'query totals')
    extra={i for pg in manifest['id_list'] for i in pg['ids']}
    require(extra==set(items)-counted and len(extra)==stats['supplement'],'ID search')
    core=list(lines(D/'reading_notes.jsonl'))
    require(len(core)==len(seeds['CORE']) and {x['id'] for x in core}==set(seeds['CORE']),'core')
    repos=list(lines(D/'repositories.jsonl'))
    repo={r['url']:r for r in repos}
    require(len(repo)==len(repos)==59,'repositories')
    for r in repos:
        if r['paths']:require(re.fullmatch('[0-9a-f]{40}',r['tree_sha']),'commit')
    pairs=list(lines(D/'paper_to_code.jsonl'));edges=set()
    for x in pairs:
        edge=(x['id'],x['repo'])
        require(edge not in edges and x['repo'] in repo and x['id'] in seeds['CORE'] and x['evidence'],str(edge))
        require(x['paper']==items[x['id']]['url'] and x['title']==items[x['id']]['title'],'article mismatch')
        edges.add(edge)
    require(len(edges)==63 and edges=={(i,r['url']) for r in repos for i in r['articles']},'curated pairs')
    c=list(lines(D/'github_candidates.jsonl'))
    require(len(c)==len({(x['id'],x['repository'].lower()) for x in c})==stats['candidate_pairs'],'candidate pairs')
    require(len({x['id'] for x in c})==stats['candidate_papers'] and len({x['repository'].lower() for x in c})==stats['candidate_repositories'],'candidates')
    require(all(x['paper']==items[x['id']]['url'] and x['status']=='candidate' for x in c),'candidate provenance')
    # Both the source kit and the staged copy live two levels below their checkout.
    # Offline verification must also work without the private PDF library.
    pdf_root='../../../../sdlc/.arxiv/pdf/'
    for name in ('ARXIV_SOURCES.md','PAPER_TO_CODE.md','PDF_TO_CODE.md'):
        text=(D/name).read_text(encoding='utf-8')
        for note in core:
            version=items[note['id']]['version']
            require(']('+pdf_root+version+'.pdf)' in text, name+' '+version)
    repo_text=(D/'REPOSITORIES.md').read_text(encoding='utf-8')
    require(all(url in repo_text for url in repo),'REPOSITORIES.md')
    tasks=(R/'SDLC_GPTR_DIFFUSION.md').read_text(encoding='utf-8')
    for n in range(12):require(f'## S{n:02d}.' in tasks,'task '+str(n))
    seen=set()
    for card in lines(R/'backlog.jsonl'):
        require(card['id'] not in seen and set(card['depends_on'])<=seen,card['id']+' dependencies')
        seen.add(card['id'])
    require(seen=={f'S{i:02d}' for i in range(12)}|{'R01','R02','R03'},'backlog')
    toy=list(lines(R/'templates/toy.jsonl'))
    require(len({x['id'] for x in toy})==len(toy)>0,'toy data')
    read(R/'templates/run.json')
    print('OK | files',len(hashes),'| queries',len(manifest['search']),'| records',len(items),
          '| reading notes',len(core),'| projects',len(repo),'| curated pairs',len(edges),
          '| candidates',len(c),'| tasks 12 | toy rows',len(toy))
if __name__=='__main__':main()
