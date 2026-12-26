"""Read-only arXiv Atom harvester, Python >= 3.10. One connection, resumable at page boundaries."""
import argparse, hashlib, json, re, sys, time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request

QUERIES = {
    "Q1": '(ti:"diffusion language" OR ti:"language diffusion" OR ti:"diffusion LLM" OR ti:"diffusion large language" OR ti:"masked diffusion" OR ti:"text diffusion" OR ti:"diffusion for text" OR ti:"discrete diffusion" OR ti:"block diffusion" OR ti:"diffusion transformer" OR ti:"autoregressive to diffusion")',
    "Q2": '(abs:"diffusion language model" OR abs:"diffusion large language model" OR abs:"language diffusion model" OR abs:"diffusion LLM" OR abs:"masked diffusion language" OR abs:"diffusion-based language model" OR abs:"block diffusion language" OR abs:"text diffusion model" OR ti:"dLLM" OR ti:"LLaDA")',
    "Q3": '((ti:diffusion OR ti:denoising) AND (ti:"text generation" OR ti:"generating text" OR ti:"text modeling" OR ti:"language modeling" OR ti:"language modelling" OR ti:"sequence to sequence" OR ti:"non autoregressive" OR ti:"token generation" OR ti:"autoregressive models" OR ti:"machine translation" OR ti:"code generation" OR ti:"text infilling" OR ti:"categorical data" OR ti:"discrete spaces"))',
    "Q4": '(abs:"diffusion transformer" OR ti:"diffusion transformers" OR ti:"diffusion-transformer")',
    "Q5": '((abs:"discrete diffusion" OR abs:"masked diffusion" OR abs:"block diffusion" OR abs:"absorbing diffusion" OR abs:"categorical diffusion" OR abs:"mask diffusion" OR abs:"uniform-state diffusion") AND (cat:cs.CL OR cat:cs.LG OR cat:stat.ML OR cat:cs.AI OR cat:cs.IT OR cat:math.PR))',
    "Q6": '((ti:diffusion OR ti:diffusive OR ti:diffusing) AND (cat:cs.CL OR abs:"non-autoregressive text" OR abs:"text generation" OR abs:"language modeling" OR abs:"autoregressive language models" OR abs:"discrete tokens"))',
    "Q7": '((ti:DiT OR ti:DiTs OR ti:"transformer diffusion" OR ti:"diffusion with transformers" OR ti:"diffusion models with transformers") AND (abs:diffusion OR ti:diffusion))',
}
DEFAULT_CUTOFF = '2026-12-25'
def clean(s):
    return " ".join((s or "").split())

def read_page(data):
    root = ET.fromstring(data)
    n = int(root.findtext('{*}totalResults'))
    start = int(root.findtext('{*}startIndex'))
    rows = []
    for entry in root.findall('{*}entry'):
        get = lambda tag: clean(entry.findtext('{*}'+tag))
        ident = get('id').split('/abs/')[-1]
        if not re.fullmatch(r'\d{4}\.\d{4,5}(v\d+)?', ident):
            raise ValueError('unexpected API id: '+ident)
        rows.append(dict(id=re.sub(r'v\d+$','',ident),version=ident, title=get('title'),
                         published=get('published')[:10],updated=get('updated')[:10],
                         author=clean(entry.findtext('{*}author/{*}name')),
                         categories=[c.get('term') for c in entry.findall('{*}category')],
                         summary=get('summary'),comment=get('comment')))
    return n,start,rows

def get_bytes(url, target):
    if target.exists():
        return target.read_bytes()
    for k in range(4):
        time.sleep(3.5 if not k else 15 * k)
        try:
            with urlopen(Request(url,headers={'User-Agent':'GPTR-Diffusion-Bibliography/1.0'}),timeout=100) as req:
                data=req.read()
            read_page(data)
            tmp=target.with_suffix('.tmp')
            tmp.write_bytes(data)
            tmp.replace(target)
            return data
        except Exception as exc:
            print(str(exc)[:160], file=sys.stderr,flush=True)
            if k==3: raise

def run(out,cutoff,keys,page_size):
    limit=date.fromisoformat(cutoff).strftime('%Y%m%d')+'2359'
    out.mkdir(parents=True, exist_ok=True)
    anomalies=[]
    for key in keys:
        q=QUERIES[key]+' AND submittedDate:[201501010000 TO '+limit+']'
        start=0
        ids=set()
        totals=[]
        pages=[]
        prefix=key+'_'+cutoff+'_'+str(page_size)
        while True:
            params=urlencode(dict(search_query=q,start=start,max_results=page_size,sortBy='submittedDate',sortOrder='ascending'))
            url='https://export.arxiv.org/api/query?'+params
            target=out/(prefix+'_'+str(start)+'.xml')
            data=get_bytes(url,target)
            total,offset,rows=read_page(data)
            size=len(rows)
            if offset!=start or (not rows and start<total):
                raise RuntimeError((key,offset,start,total,size))
            totals.append(total)
            ids.update(r['id'] for r in rows)
            pages.append(dict(start=start,size=size,reported=total,sha256=hashlib.sha256(data).hexdigest(),file=target.name))
            print(key,start,size,total,'unique',len(ids),flush=True)
            start+=size
            if start>=total: break
            if start>30000: raise RuntimeError('Split this query into non-overlapping time ranges.')
        complete=(len(ids)==start==total and len(set(totals))==1)
        if not complete: anomalies.append(key)
        manifest=dict(key=key,query=q,cutoff=cutoff,sort='submittedDate ascending',page_size=page_size,
                      endpoint='https://export.arxiv.org/api/query',time=datetime.now(timezone.utc).isoformat(),
                      pages=pages,unique=len(ids),complete=complete)
        (out/(prefix+'.json')).write_text(json.dumps(manifest,indent=2),encoding='utf8')
    if anomalies: raise SystemExit('Coverage anomaly: '+', '.join(anomalies))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='a new or interrupted cache directory')
    p.add_argument('--cutoff',default=DEFAULT_CUTOFF)
    p.add_argument('--queries',nargs='+',choices=QUERIES,default=list(QUERIES))
    p.add_argument('--page-size',type=int,default=400)
    a=p.parse_args()
    if not 1<=a.page_size<=1000: p.error('Choose a page size between 1 and 1000.')
    run(a.out,a.cutoff,a.queries,a.page_size)
