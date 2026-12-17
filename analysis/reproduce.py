"""Offline analysis using archived labels and predictions. Only Python 3.10+ is needed."""
from pathlib import Path
import hashlib
import csv
from collections import Counter, defaultdict
from statistics import mean
from math import sqrt
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
QA = ROOT / 'data/qa'

def load(path):
    with path.open(encoding='utf8', newline='') as src:
        return list(csv.DictReader(src))

def save(name, header, rows):
    with (OUT/name).open('w', encoding='utf8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header.split())
        writer.writerows(rows)

def evaluate():
    ids = {q['id'] for q in load(QA/'questions.csv')}
    assert len(ids) == 130
    groups = sorted(m+n for m in 'DGQ' for n in '123')
    all_ids = set()
    counts = []
    for group in groups:
        rows = load(QA/'responses'/f'{group}.csv')
        assert len(rows)==130 and {a['question_id'] for a in rows} == ids
        assert all(a['group']==group and a['answer_id']==group+'_'+a['question_id'] for a in rows)
        all_ids.update(a['answer_id'] for a in rows)
        for panel,dim,scale in [
                ('a','quality',['Correct','Inaccurate','Wrong']),
                ('b','evidence',['Full','Partial','Unsupported','No source'])]:
            tally = Counter()
            for r in rows:
                left, right = (r[dim+'_'+actor] for actor in ('ds','qw'))
                assert left in scale and right in scale
                tally[left if left==right else 'Disagreement'] += 1
            for category in scale+['Disagreement']:
                n = tally[category]
                counts.append([panel,group,rows[0]['model'],rows[0]['method'],category,n,130,round(n*100/130,6)])
            print(group,dim,scale[0],tally[scale[0]],'/ 130')
    save('counts.csv','panel group model method category n N percentage',counts)
    slots = load(QA/'locators.csv')
    edges = {e['edge'] for e in load(QA/'graph.csv')}
    assert len(edges)==3972
    assert Counter(a['answer_id'] for a in slots)==Counter({i:5 for i in all_ids})
    assert all(not a['edge'] or a['edge'] in edges for a in slots)
    assert len({(a['answer_id'],a['slot']) for a in slots})==5850

def models():
    metrics=[]
    tests=[]
    for name in ['ys','pv']:
        rows=load(ROOT/'data/ml'/f'{name}.csv')
        assert Counter(a['split'] for a in rows)=={'training':81,'test':27}
        test=[a for a in rows if a['split']=='test']
        key=lambda a: tuple(a[k] for k in ['time_min','ns_g','op_g','wb'])
        print(name,'distinct input combinations',len(set(map(key,rows))))
        tests.append(set(map(key,test)))
        y=[float(r['measured']) for r in test]
        error=[float(r['archived_prediction'])-float(r['measured']) for r in test]
        ss=sum(e*e for e in error)
        metrics.append([name,1-ss/sum((v-mean(y))**2 for v in y),sqrt(ss/len(y)),
                        mean(error),mean(map(abs,error)),max(error),max(map(abs,error))])
    print('Test input combinations in common',len(tests[0]&tests[1]))
    save('metrics.csv','target r2 rmse mean_signed_error mae max_signed_error max_absolute_error',metrics)

def check():
    for line in (ROOT/'SHA256SUMS').read_text('utf8').splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('File hash mismatch: '+name)

if __name__=='__main__':
    check()
    evaluate()
    models()
