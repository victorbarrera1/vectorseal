"""VectorSeal: portable index compatibility and retrieval preflight."""
from __future__ import annotations
import argparse, hashlib, json, math, re, sys
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable

ROOT=Path(__file__).parent
MODEL_A='sentence-transformers/all-MiniLM-L6-v2'
MODEL_B='sentence-transformers/paraphrase-MiniLM-L3-v2'
REVISION_A='08b0509821a5f27c1977448d324e48f1d3c9bcef'
REVISION_B='4056ec5a34457110fd02a60216d646e012dbd988'
REVISIONS={MODEL_A:REVISION_A,MODEL_B:REVISION_B}

@dataclass(frozen=True)
class Manifest:
    model: str
    revision: str
    pooling: str
    normalization: str
    metric: str
    corpus_sha256: str
    dimension: int

def corpus_hash(records):
    blob=json.dumps(records,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return hashlib.sha256(blob).hexdigest()

def manifest(model, corpus, *, revision=None, pooling='mean-mask', normalization='l2', metric='cosine', dimension=384):
    return Manifest(model,revision or REVISIONS.get(model,'unknown'),pooling,normalization,metric,corpus_hash(corpus),dimension)

def check_compatibility(index_manifest, query_manifest):
    a=asdict(index_manifest) if isinstance(index_manifest,Manifest) else index_manifest
    b=asdict(query_manifest) if isinstance(query_manifest,Manifest) else query_manifest
    keys=('model','revision','pooling','normalization','metric','corpus_sha256','dimension')
    mismatches=[]
    for k in keys:
        if not isinstance(a,dict) or not isinstance(b,dict) or k not in a or k not in b or a[k]!=b[k]:
            mismatches.append({'field':k,'index':a.get(k) if isinstance(a,dict) else None,'query':b.get(k) if isinstance(b,dict) else None})
    return {'compatible':not mismatches,'mismatches':mismatches,'message':'Compatible fingerprint.' if not mismatches else 'Blocked: fingerprint mismatch ('+', '.join(x['field'] for x in mismatches)+').' }

def tokenize(s): return re.findall(r"[a-záéíóúñü0-9]+",s.lower())
def cos(a,b):
    dot=sum(x*y for x,y in zip(a,b)); na=math.sqrt(sum(x*x for x in a)); nb=math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0.0

def fixture_vectors(texts, family):
    """Clearly synthetic lexical feature vectors; not a language model."""
    # independent deterministic hashing makes cross-family comparisons nontrivial
    dim=384; out=[]
    for text in texts:
        v=[0.0]*dim
        for tok in tokenize(text):
            h=hashlib.sha256((family+'|'+tok).encode()).digest(); i=int.from_bytes(h[:4],'big')%dim
            v[i]+=1.0
        n=math.sqrt(sum(x*x for x in v)) or 1
        out.append([x/n for x in v])
    return out

def synthetic_records():
    # Original CC0 knowledge cards: six paraphrases per topic, 8 topics = 48.
    themes=[
      ('vector-index','A vector index stores embeddings for fast nearest-neighbor search.','Find similar documents from their numerical vectors.'),
      ('cosine','Cosine similarity compares the angle between two vectors.','Use cosine distance to rank semantically close embeddings.'),
      ('normalization','L2 normalization scales vectors to unit length.','Normalize embedding magnitude before cosine comparison.'),
      ('pooling','Mean pooling averages token representations into one sentence vector.','Sentence embeddings combine token states with attention masks.'),
      ('revision','A model revision pins an immutable repository commit.','Pin the encoder weights to a specific model commit.'),
      ('safetensors','Safetensors stores tensor weights without pickle execution.','Load model weights with the safer safetensors format.'),
      ('recall','Recall at k checks whether a relevant result appears in top k.','Measure retrieval quality by relevant hits among ranked candidates.'),
      ('fingerprint','An index fingerprint records how its vectors were created.','Reject an index when encoder settings or corpus hash differ.')]
    forms=[
      lambda a,b:f'{a} {b}',
      lambda a,b:f'How does {a}? {b}',
      lambda a,b:f'Explain {a}: {b}',
      lambda a,b:f'In retrieval, {a}. {b}',
      lambda a,b:f'Embedding note about {a}. {b}',
      lambda a,b:f'For search systems, {a}; {b}',
    ]
    records=[]
    for theme,(tag,base,query) in enumerate(themes):
      for j in range(6):
        text=forms[j](tag,base if j%2==0 else themes[theme][2])
        records.append({'id':f'card-{theme+1:02}-{j+1:02}','text':text,'labels':[tag], 'query':query if j==0 else f'What is {tag} in vector search?','relevant_ids':[f'card-{theme+1:02}-{k+1:02}' for k in range(6)]})
    return records

RECORDS=synthetic_records()
def ranking_metrics(qvecs,dvecs,records):
    recalls={1:0.0,3:0.0}; rr=0.0; details=[]; n=len(records)
    for i,q in enumerate(qvecs):
        order=sorted(range(n),key=lambda j:(-cos(q,dvecs[j]),records[j]['id']))
        relevant=set(records[i]['relevant_ids']); ranks=[rank+1 for rank,j in enumerate(order) if records[j]['id'] in relevant]
        for k in recalls: recalls[k]+=float(any(records[j]['id'] in relevant for j in order[:k]))
        rr+=1/(ranks[0] if ranks else n+1)
        details.append({'query':records[i]['query'],'top1':records[order[0]]['id'],'relevant_rank':ranks[0] if ranks else None})
    return {'recall_at_1':recalls[1]/n,'recall_at_3':recalls[3]/n,'mrr':rr/n,'queries':n,'details':details}

def benchmark(mode='fixture'):
    rec=RECORDS; texts=[r['text'] for r in rec]; queries=[r['query'] for r in rec]
    if mode=='fixture':
        qa=fixture_vectors(queries,'A'); da=fixture_vectors(texts,'A'); qb=fixture_vectors(queries,'B'); db=fixture_vectors(texts,'B')
        source='fixture: deterministic hashed lexical vectors; not neural model output'
    elif mode=='models':
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
        except ImportError as e: raise RuntimeError('Real mode needs optional dependencies: pip install -e .[models]') from e
        def encode(model, values):
            tok=AutoTokenizer.from_pretrained(model,revision=REVISIONS[model],trust_remote_code=False)
            net=AutoModel.from_pretrained(model,revision=REVISIONS[model],trust_remote_code=False,use_safetensors=True)
            net.eval(); result=[]
            with torch.no_grad():
                for st in range(0,len(values),16):
                    batch=tok(values[st:st+16],padding=True,truncation=True,max_length=128,return_tensors='pt')
                    hidden=net(**batch).last_hidden_state; mask=batch['attention_mask'].unsqueeze(-1)
                    pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                    result.extend(torch.nn.functional.normalize(pooled,p=2,dim=1).tolist())
            return result
        qa,da,qb,db=encode(MODEL_A,queries),encode(MODEL_A,texts),encode(MODEL_B,queries),encode(MODEL_B,texts)
        source='real local model inference; Hugging Face safetensors; trust_remote_code=False'
    else: raise ValueError('mode must be fixture or models')
    result={'mode':mode,'source':source,'corpus_size':len(rec),'conditions':{'A/A':ranking_metrics(qa,da,rec),'B/B':ranking_metrics(qb,db,rec),'A/B':ranking_metrics(qa,db,rec)},'manifests':{'A':asdict(manifest(MODEL_A,rec)),'B':asdict(manifest(MODEL_B,rec))},'compatibility_A_index_B_query':check_compatibility(manifest(MODEL_A,rec),manifest(MODEL_B,rec))}
    return result

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/','/index.html'):
            html_path=ROOT/'index.html'
            if not html_path.exists(): html_path=Path(sys.prefix)/'share'/'vectorseal'/'index.html'
            data=html_path.read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        elif self.path=='/api/benchmark':
            from urllib.parse import parse_qs, urlsplit
            mode=parse_qs(urlsplit(self.path).query).get('mode',['fixture'])[0]
            try: self._json(benchmark(mode))
            except Exception as e: self._json({'error':str(e)},400)
        else: self._json({'error':'not found'},404)
    def do_POST(self):
        if self.path=='/api/benchmark':
            try: mode=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))).decode()).get('mode','fixture'); self._json(benchmark(mode))
            except Exception as e: self._json({'error':str(e)},400)
        elif self.path=='/api/check':
            try:
                d=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))).decode()); self._json(check_compatibility(d['index'],d['query']))
            except Exception as e: self._json({'error':str(e)},400)
        else: self._json({'error':'not found'},404)
    def _json(self,data,status=200):
        b=json.dumps(data,ensure_ascii=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self,*a): pass

def main():
    p=argparse.ArgumentParser(prog='vectorseal'); sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('serve').add_argument('--host',default='127.0.0.1'); sub.choices['serve'].add_argument('--port',type=int,default=3000)
    b=sub.add_parser('benchmark'); b.add_argument('--mode',choices=['fixture','models'],default='fixture'); b.add_argument('--out')
    c=sub.add_parser('check'); c.add_argument('index'); c.add_argument('query')
    a=p.parse_args()
    if a.cmd=='serve': print(f'VectorSeal at http://{a.host}:{a.port}'); ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
    elif a.cmd=='benchmark':
        result=benchmark(a.mode); payload=json.dumps(result,ensure_ascii=False,indent=2)
        if a.out: Path(a.out).write_text(payload+'\n',encoding='utf-8')
        else: print(payload)
    else:
        result=check_compatibility(json.loads(Path(a.index).read_text()),json.loads(Path(a.query).read_text())); print(json.dumps(result,indent=2)); sys.exit(0 if result['compatible'] else 2)
if __name__=='__main__': main()
