"""Rebuild passage rankings and graph candidates from locally supplied text."""
from pathlib import Path
import csv, json, re, unicodedata, functools
from collections import Counter,defaultdict
import hashlib
from reproduce import ROOT, OUT, QA, load
from graph import records
import sys
sys.path.insert(0,str(ROOT/'domain-knowledge-graph-builder/scripts'))
from query_entity_influences import parse_cypher,query
from query_entity_with_pdf_evidence import find_candidate_sources
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def norm(s):
    return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKC',s).lower())

def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')

def restore(r):
    key=r['pdf']+'#'+r['page']
    a=int(r['start'])
    b=a+int(r['length'])
    chunk=normalized[key][a:b]
    if hashlib.sha256(chunk.encode()).hexdigest()[:16]!=r['fingerprint']:
        raise ValueError('Text differs at '+key+' for '+r.get('edge','')+'. Verify PDF and extraction.')
    index=indices[key]
    return pages[key][index[a]:index[b-1]+1]

def combine(graph_items,passages):
    selected=[]
    for r in graph_items[:3]+passages:
        if all(norm(r['text'])!=norm(q['text']) for q in selected):
            selected.append(r)
        if len(selected)==5:
            break
    return selected

Q={q['id']:q['question'] for q in load(QA/'questions.csv')}
M={r['file']:{'DOI':r['doi'],'题名':r['title']} for r in load(QA/'corpus.csv')}
W=OUT
pages={}
indices={}
normalized={}
local=ROOT/'local/pages.json'
if not local.exists():
    raise SystemExit('Supply local/pages.json first. See README.md.')
raw=json.loads(local.read_text(encoding='utf-8-sig'))
H=[]

def tidy(t):
 t=unicodedata.normalize('NFKC',t).replace('\x02','').replace('\xad','').replace('−','-').replace('‐','-')
 return ' '.join(re.sub(r'(?<=[a-z])-\s*[\r\n]+\s*(?=[a-z])','',t).split())

for rec in load(QA/'corpus.csv'):
 file=rec['file']
 end=int(rec['reference_page'])
 off=int(rec['offset'])
 for pn,s in enumerate(raw[file][:end],1):
   if pn==end:s=s[:off]
   text=tidy(s);pages[f'{file}#{pn}']=text
   if pn==1:text=re.split(r'(?i)\babstract\s*:?[ ]*',text,maxsplit=1)[-1]
   units=[]
   for t in re.split(r'(?<=[.?!])\s+(?=[(A-Z0-9“])',text):
    units.extend(re.findall(r'.{1,640}(?:\s|$)',t))
   for i,t in enumerate(units):
    z=t.strip()
    if len(z)<52 or sum(c.isalpha() for c in z)<len(z)*.55:continue
    for v in units[i+1:i+3]:
     if len(z)+len(v)>648 or len(z)>415:break
     trial=z+' '+v.strip()
     if trial not in text:break
     z=trial
    if z not in text or re.search(r'http[s]?://|\[crossref\]|copyright|@|university|author contributions|downloaded from|data availability|creative commons|all rights reserved|\x00',z,re.I):continue
    H.append([file,pn,z])

for key,text in pages.items():
    normalized[key]=norm(text)
    indices[key]=[m.start() for m in re.finditer('[a-zA-Z0-9]',text)]
G=records()
for r,meta in zip(G,load(QA/'graph.csv')):
    r['original_sentence']=r['sentence']=restore(meta)
    r['scope']=''
def terms(t):
 s=unicodedata.normalize('NFKC',t).casefold()
 for pattern,rep in [(r'\b(?:w/b|w:b)\b','water binder ratio'),('pre[- ]?shear','preshear'),('build[- ]up','buildup'),('agglomerat[a-z]+','agglomerate'),('viscosit[a-z]+','viscosity'),('thixotrop[a-z]+','thixotropy'),('nano[- ]?silica|nano[- ]?sio2','nanosilica'),(r'\b([a-z]{4,}[^s])s\b',r'\1')]:s=re.sub(pattern,rep,s)
 return s
def index(strings):
 v=TfidfVectorizer(ngram_range=(1,2),stop_words='english',sublinear_tf=True,dtype=np.float32)
 X=v.fit_transform([terms(s) for s in strings]).T.tocsr()
 def sim(t):return (v.transform([terms(t)])@X).toarray()[0]
 return sim
def checked(file,pn,s):
 key=f'{file}#{pn}';needle=norm(s)
 if len(needle)<16 or needle not in normalized[key]:raise ValueError((file,pn,s[:50]))
 exact='literal' if s in pages[key] else 'alnum'
 doc=[dict(source_pdf=file,source_path=file,pages=[dict(page=pn,text=normalized[key])])]
 hit=find_candidate_sources(needle,doc,top_k=1);assert hit[0]['method']=='exact'
 return dict(pdf=file,page=pn,doi=M[file]['DOI'],title=M[file]['题名'],text=s,match=exact)
def valid(t):
 return len(t)<=650 and sum(c.isalpha()for c in t)>=.55*len(t) and not re.search(r'http[s]?://|\[crossref\]|copyright|@|university|author contributions|downloaded from|data availability|creative commons|all rights reserved|\x00',t,re.I)
E=[];inc=defaultdict(list);out=defaultdict(list)
for j,g in enumerate(G):
 edge,=parse_cypher(g['cypher'])
 a,b=[(edge[t]['name'],edge[t]['label'])for t in ('source','target')]
 E.append((a,edge['relationship'],b))
 assert g['doi']==M[g['source_pdf']]['DOI'] and norm(g['original_sentence']) in normalized[g['source_pdf']+'#'+str(g['page'])]
 if valid(g['original_sentence']):out[a].append(j);inc[b].append(j)
N=sorted(set(inc)|set(out));node={a:i for i,a in enumerate(N)}
def triple(i):
 a,r,b=E[i];return a[0]+' -'+r+'-> '+b[0]
def graph_ev(i):
 g=G[i];return dict(**checked(g['source_pdf'],g['page'],g['original_sentence']),edge=g['edge_id'],relation=triple(i),scope=g['scope'])
nsim=index([a[0] for a in N])
esim=index([a[0]+' '+b[0]+' '+g['scope']+' '+g['original_sentence'] for g,(a,r,b) in zip(G,E)])
@functools.lru_cache(maxsize=800)
def direct(n):
 name=N[n][0]
 indexes=sorted(set(inc[N[n]]+out[N[n]]))
 rs=query([G[i]for i in indexes],name)
 return tuple(indexes[x['record_index']-1]for x in rs)
def propose(question):
 a=nsim(question);b=esim(question)
 ranks=sorted(range(len(N)),key=lambda i:-(float(a[i])+.48*max([float(b[j])for j in inc[N[i]]+out[N[i]]]+[0])+.12*(terms(N[i][0]) in terms(question))))
 return [[i,*N[i]]for i in ranks[:22]]
def graph_search(question,selected,keywords):
 seeds=[i for i in selected if isinstance(i,int) and i in range(len(N))][:5]
 txt=question+' '+keywords[:260];sc=.45*esim(question)+.55*esim(txt)
 if not seeds:seeds=[x[0] for x in propose(txt)[:3]]
 local=set()
 for n in seeds:local.update(direct(n))
 eligible=set(int(i)for i in np.argsort(-sc,kind='stable')[:12] if valid(G[i]['original_sentence']))
 S=set(N[n] for n in seeds)
 def base(i):return float(sc[i])+.045*int(i in local)+.04*int(E[i][0] in S and E[i][2] in S)
 ranked=sorted(local|eligible,key=lambda i:(-base(i),i))
 paths=set()
 for i in ranked[:60]:
  a,_,b=E[i]
  for j in sorted(out[b],key=lambda x:-base(x))[:5]:
   if a!=E[j][2] and sc[j]>.006:paths.add((i,j))
  for j in sorted(inc[a],key=lambda x:-base(x))[:5]:
   if b!=E[j][0] and sc[j]>.006:paths.add((j,i))
 def val(x):
  i,j=x;return base(i)+base(j)+.65*min(base(i),base(j))+.09*(G[i]['source_pdf']==G[j]['source_pdf'])+.06*(E[i][0]in S and E[j][2]in S)
 chosen=[];tab=Counter()
 for i,j in sorted(paths,key=lambda x:(-val(x),x)):
  if max(tab[i],tab[j])>=2 or G[i]['original_sentence']==G[j]['original_sentence']:continue
  chosen.append([i,j]);tab[i]+=1;tab[j]+=1
  if len(chosen)==5:break
 single=[];seen=set()
 for j in ranked:
  if G[j]['original_sentence'] in seen:continue
  single.append(j);seen.add(G[j]['original_sentence'])
  if len(single)==10:break
 pool=list(dict.fromkeys(single+[i for pair in chosen for i in pair]))
 return dict(seeds=[[n,*N[n]]for n in seeds],local_count=len(local),one=single,two=chosen,items=[[i,triple(i),G[i]['scope'][:85],G[i]['original_sentence'][:230]]for i in pool])
def rag():
 sim=index([z[2]for z in H]);data={}
 for q,t in Q.items():
  score=sim(t);seen=set();chosen=[]
  for j in np.argsort(-score,kind='stable'):
   f,p,s=H[j]
   if (f,p) in seen or s in [z['text'] for z in chosen] or not valid(s):continue
   chosen.append(checked(f,p,s));seen.add((f,p))
   if len(chosen)==5:break
  assert len(chosen)==5;data[q]=chosen
 write(W/'rag.json',data)

if __name__=='__main__':
    rag()
    candidates={i:propose(text) for i,text in Q.items()}
    write(OUT/'node_candidates.json',candidates)
    print('Passages',len(H),'edges',len(G),'questions',len(candidates))
    # Example call with the first three candidates. No LLM is invoked.
    seed=[r[0] for r in candidates['Q001'][:3]]
    write(OUT/'example_query.json',graph_search(Q['Q001'],seed,''))
