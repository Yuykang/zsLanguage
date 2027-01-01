"""Three inference conditions. Reads inputs without reference translations."""
import csv, hashlib, io, json, sys, tempfile, zipfile
from pathlib import Path
import torch

base = Path('/content/drive/MyDrive/zhongshan_dialect')
mode = sys.argv[1]
assert mode in ('asr','text') and torch.cuda.is_available()
out = base / f'zs_probe1230_{mode}.csv'
torch.manual_seed(42)
print(mode, torch.cuda.get_device_name(), flush=True)
if out.exists():
    with out.open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == (20 if mode=='asr' else 46)
    sys.exit(0)

def asr():
    from qwen_asr import Qwen3ASRModel
    data = (base/'zs_blind20_1230.zip').read_bytes()
    assert hashlib.sha256(data).hexdigest() == '0fea00425c55e0b43056205e52dfe89153488065ddbe7521028c2e6ec149209f'
    model = Qwen3ASRModel.from_pretrained('Qwen/Qwen3-ASR-1.7B', dtype=torch.float16,
        device_map='cuda:0', max_inference_batch_size=1, max_new_tokens=100)
    with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(io.BytesIO(data)) as z:
        for i in range(1,21):
            p = Path(d)/f'b{i:02}.wav'
            p.write_bytes(z.read(p.name))
            r = model.transcribe(audio=str(p), language=None)[0]
            yield i, r.text, r.language

def translate():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    src = json.loads((base/'zs_probe1230_inputs.json').read_text(encoding='utf8'))
    assert len(src)==46
    name='Qwen/Qwen3-4B-Instruct-2507'
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map='cuda:0').eval()
    def predict(s, gloss):
        msg='把下面一句钟山土话原词译成自然、忠实的简体普通话。拉丁字母可能是方音记法。保留问句、否定和数量，不添加信息。只输出译文。'
        if gloss:
            msg+='参考词义（仅供按语境选择）：'+gloss
        prompt=tok.apply_chat_template([dict(role='user',content=msg+'\n原词：'+s)], tokenize=False,add_generation_prompt=True)
        x=tok(prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
        y=model.generate(**x,do_sample=False,max_new_tokens=80,pad_token_id=tok.eos_token_id)
        return tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip()
    for i,s,g in src:
        plain=predict(s,'')
        yield i,plain,predict(s,g) if g else plain

tmp=out.with_suffix('.partial')
with torch.inference_mode(),tmp.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','hyp','language'] if mode=='asr' else ['id','plain','gloss'])
    for n,row in enumerate(asr() if mode=='asr' else translate(),1):
        w.writerow(row)
        f.flush()
        print(mode,n,flush=True)
assert n==(20 if mode=='asr' else 46)
tmp.rename(out)
print('PROBE_OK',mode,n)
