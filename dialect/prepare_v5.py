from pathlib import Path
import csv,random,re
def merge(base):
    def read(name):
        with (base/name).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    old=read("metadata_v4_spoken_24_20261224.csv")
    rows=read("metadata_v5_semantic_20261230.csv")
    pool=[r["audio_file"] for r in old if r["split"]=="train" and r["speaker"]=="me"]
    assert len(pool)==274
    dev=random.Random(42).sample(pool,14)
    labels={r["audio_file"]:r["spoken_text"] for r in old if r["spoken_text"]}
    assert len(labels)==24
    for r in read("钟山土话_语义复核_20261228_028-037.csv"):
        labels["clips/"+r["audio_file"]]=r["spoken_text"]
    for r in read("钟山土话_错位审计_20261230_207_230-240_人工复核完成.csv"):
        k="clips/"+r["source_audio_id"]
        assert k not in labels or k=="clips/zs_230.wav"
        labels[k]=labels.get(k,"")+r["spoken_text_user_verbatim"]
    assert len(labels)==46 and not set(dev).intersection(labels)
    assert len(rows)==len({r["audio_file"] for r in rows})==313
    for split,count in [("val_same",15),("val_family",13)]:
        def refs(data):
            return {r["audio_file"]:r["meaning_zh"] for r in data if r["split"]==split}
        assert refs(rows)==refs(old) and len(refs(rows))==count
    for r in rows:
        k=r["audio_file"]
        assert r["meaning_zh"].strip()
        if k in labels:
            assert r["split"]=="train" and r["speaker"]=="me"
        r["spoken_text"]=re.sub(r"（[^）]*）|\([^)]*\)","",labels.get(k,"")).strip()
    assert sum(bool(r["spoken_text"]) for r in rows)==46
    return rows,dev
