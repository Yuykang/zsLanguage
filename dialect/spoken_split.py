"""Run9: fixed speaker, spoken text only."""
import json, random, unicodedata
from pathlib import Path

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s.lower()) if c.isalnum())

def split(base):
    rows=json.loads((base/'zs_probe1230_inputs.json').read_text(encoding='utf8'))
    labels={i:norm(s) for i,s,_ in rows}
    assert len(labels)==46 and all(labels.values())
    ids=sorted(set(labels)-{239,240})
    random.Random(42).shuffle(ids)
    train,dev,test=ids[10:]+[239,240],ids[5:10],ids[:5]
    assert len(train)==36 and len(set(labels.values()))==46
    vocab=sorted(set(''.join(labels[i] for i in train)))
    for group in (dev,test):
        chars=''.join(labels[i] for i in group)
        print(group,'unseen',sum(c not in vocab for c in chars),'/',len(chars))
    return labels,train,dev,test,vocab

def distance(a,b):
    d=list(range(len(b)+1))
    for c in a:
        e=[d[0]+1]
        for j,x in enumerate(b):
            e.append(min(e[-1]+1,d[j+1]+1,d[j]+(c!=x)))
        d=e
    return d[-1]
