"""Export the screened QA graph to the Skill format, without source passages."""
from reproduce import load, QA, OUT
import re
import json

def records():
    doi={r['file']:r['doi'] for r in load(QA/'corpus.csv')}
    result=[]
    for r in load(QA/'graph.csv'):
        h,t=r['head'],r['tail']
        a,b,rel=r['head_type'],r['tail_type'],r['relation']
        for name in [a,b,rel]:
            if not re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]*',name):
                raise ValueError(name)
        cypher=(f'MERGE (a:{a} {{name: {json.dumps(h,ensure_ascii=False)}}})\n'
                f'MERGE (b:{b} {{name: {json.dumps(t,ensure_ascii=False)}}})\n'
                f'MERGE (a)-[:{rel}]->(b)')
        result.append(dict(edge_id=r['edge'],source_pdf=r['pdf'],page=int(r['page']),
                           doi=doi[r['pdf']],cypher=cypher,sentence='',
                           entities=[dict(name=h,label=a),dict(name=t,label=b)]))
    return result

if __name__=='__main__':
    target=OUT/'qa_graph.json'
    data=records()
    target.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
    print(len(data),'QA edges exported')
