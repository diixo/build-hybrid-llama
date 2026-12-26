"""Assemble arXiv metadata and candidate links. No third-party libraries or remote code."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from harvest_arxiv import get_bytes, read_page, QUERIES, DEFAULT_CUTOFF

ROOT=Path(__file__).resolve().parents[1]
def write_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def jsonl(p,rows):
    with p.open('w',encoding='utf-8') as f:
        for row in rows: print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=f)

def tags(r):
    s=r['title']+' '+r['summary']
    patterns={
      'language':r'\b(?:llada\w*|d[ -]?llms?|diffullama|diffugpt|diffusion (?:large )?language|language diffusion|(?:text|code) (?:diffusion|generation|infilling)|machine translation|masked language model\w*|text-to-text|(?:large )?language model(?:s|ing|ling)?)\b',
      'discrete':r'\b(?:masked|discrete|block|categorical|absorbing|multinomial|mask) (?:state |token )?diffusion|\b(?:D3PM|MDLM|SEDD|MD4)\b',
      'dit':r'\bdiffusion[- ]transformers?\b|\bDiTs?\b|\btransformer[- ]based diffusion',
      'multimodal':r'\b(?:vision|multimodal|text-to-image|text-to-video|text-to-speech|video|images?|audio|speech|3D|visual|robotics?|actions?)\b',
      'conversion':r'autoregressive[- ]to[- ]diffusion|AR[- ]to[- ](?:D|diffusion)|(?:convert|adapt|transfer)\w*.{0,40}autoregressive|pre[- ]?trained autoregressive',
      'inference':r'\b(?:samplers?|samplin[g]|decoding|inference|kv.cache)\b',
      'theory':r'\b(?:elbo|theorems?|variational|likelihood|estimator|theoretical|convergence|theory|entropy|score matching|probability ratios)\b'}
    found=[k for k,p in patterns.items() if re.search(p,s,re.I)]
    if 'cs.CL' in r['categories'] and 'language' not in found: found.append('language')
    return found

# Only unambiguous repository-shaped strings. No crawling or execution.
LINK=re.compile(r'(?<![A-Za-z0-9_.-])(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]{1,39})/([A-Za-z0-9_.-]+)',re.I)
def candidates(r):
    out={}
    for field in ['summary','comment']:
        for hit in LINK.finditer(r[field]):
            owner,project=hit.groups()
            project=re.sub(r'\.git$','',project.rstrip('.'),flags=re.I)
            if owner.lower() in {'orgs','users','topics','settings','features','sponsors','search','marketplace','collections'} or not project.strip('._-'):continue
            key=(owner+'/'+project).lower()
            row=out.setdefault(key,dict(id=r['id'],paper='https://arxiv.org/abs/'+r['version'],
                repository='https://github.com/'+owner+'/'+project,fields=[],status='candidate'))
            if field not in row['fields']: row['fields'].append(field)
    return [out[k] for k in sorted(out)]

def build(cache,out,seeds_path,cutoff,ps,fetch):
    out.mkdir(exist_ok=True,parents=True)
    seeds=json.loads(seeds_path.read_text(encoding='utf-8'))
    docs={}; origins={}; manifests=[]
    def add(r,k):
        i=r['id']
        def v(x): return int(x['version'].partition('v')[-1] or '0')
        if i not in docs or v(r)>v(docs[i]): docs[i]=r
        origins.setdefault(i,set()).add(k)
    for k,q in QUERIES.items():
        m=json.loads((cache/f'{k}_{cutoff}_{ps}.json').read_text(encoding='utf-8'))
        if not m['complete'] or not m['query'].startswith(q+' AND submittedDate:'): raise ValueError(k)
        count=0; ids=set()
        for p in m['pages']:
            data=(cache/p['file']).read_bytes()
            n,offset,rows=read_page(data)
            if (sha256(data).hexdigest()!=p['sha256'] or len(rows)!=p['size'] or
                count!=offset or offset!=p['start'] or p['reported']!=n or n!=m['unique']): raise ValueError(p)
            for r in rows: add(r,k); ids.add(r['id'])
            count+=len(rows)
        if count!=len(ids) or len(ids)!=m['unique']:raise ValueError(k+' inconsistent')
        manifests.append(m)
    hits=len(docs)
    extra=sorted(set().union(*seeds.values())-set(docs))
    supplement=[]
    for start in range(0,len(extra),60):
        part=extra[start:start+60]
        uri='https://export.arxiv.org/api/query?'+urlencode(dict(id_list=','.join(part),max_results=len(part)))
        path=cache/('extra.xml' if not start else 'extra_'+str(start)+'.xml')
        if not path.exists() and not fetch: raise SystemExit('Use --fetch-missing with an isolated cache')
        data=get_bytes(uri,path)
        rows=read_page(data)[2]
        if {r['id'] for r in rows}!=set(part):raise ValueError('Seed mismatch. Use a fresh cache and verify IDs.')
        for r in rows:
            if r['published']>cutoff:raise ValueError('future seed '+r['id'])
            add(r,'ID_LIST')
        supplement.append(dict(ids=part,sha256=sha256(data).hexdigest(),file=path.name,request=uri))
    for k,ls in seeds.items():
        for i in ls: origins[i].add(k)
    arxiv=[]; links=[]
    for i in sorted(docs):
        r=docs[i]; t=tags(r)
        queue=('core' if 'CORE' in origins[i] else 'language' if 'language' in t else 'discrete' if 'discrete' in t else 'dit' if 'dit' in t else 'other')
        x={k:v for k,v in r.items() if k not in ('summary','comment','author')}
        x.update(first_author=r['author'],url='https://arxiv.org/abs/'+r['version'],origins=sorted(origins[i]),queue=queue,tags=t)
        arxiv.append(x)
        links+=candidates(r)
    jsonl(out/'arxiv_index.jsonl',arxiv)
    jsonl(out/'github_candidates.jsonl',links)
    with (out/'arxiv_index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','version','title','first_author','published','updated','categories','url','origins','queue','tags'])
        w.writeheader()
        for row in arxiv:
            def safe(v):
                val=' '.join(v) if isinstance(v,list) else v
                return "'"+val if val.lstrip().startswith(('=','+','-','@')) else val
            w.writerow({k:safe(v) for k,v in row.items()})
    stats=dict(cutoff=cutoff,queries={m['key']:m['unique'] for m in manifests},raw=sum(m['unique'] for m in manifests),
        query_union=hits,supplement=len(extra),index=len(arxiv),survey=len(set(seeds['SURVEY'])),
        queues=dict(Counter(x['queue'] for x in arxiv)),candidate_pairs=len(links),
        candidate_papers=len({x['id'] for x in links}),candidate_repositories=len({x['repository'].lower() for x in links}))
    write_json(out/'coverage.json',stats)
    write_json(out/'search_manifest.json',dict(search=manifests,id_list=supplement,seeds_sha256=sha256(seeds_path.read_bytes()).hexdigest()))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',type=Path,default=ROOT/'research'/'seeds.json')
    p.add_argument('--fetch-missing',action='store_true')
    p.add_argument('--cutoff',default=DEFAULT_CUTOFF)
    p.add_argument('--page-size',type=int,default=400)
    a=p.parse_args()
    build(a.cache,a.out,a.seeds,a.cutoff,a.page_size,a.fetch_missing)
