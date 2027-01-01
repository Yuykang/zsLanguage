import sys, copy
import torch, numpy as np, soundfile as sf
from torch import nn
from spoken_split import split, distance, norm, Path, random, json

base=Path('/content/drive/MyDrive/zhongshan_dialect')
mode=sys.argv[1]
assert mode in ('xls','fun') and torch.cuda.is_available()
labels,train,dev,test,vocab=split(base)
out=base/'checkpoints'/('zs_spoken9_'+mode)
scale = len(sys.argv) > 2
if scale:
    from scale_split import subset
    assert mode == 'fun'
    size = int(sys.argv[2])
    train,vocab,stats,period = subset(labels,train,dev,test,size)
    out = base/'checkpoints'/f'zs_spoken10_fun_{size}'
out.mkdir(exist_ok=True)
if (out/'result.json').exists():
    print('already complete')
    sys.exit(0)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
DEVICE='cuda:0'
paths={i:str(base/f'clips/zs_{i:03d}.wav') for i in labels}
audio={}
for i,path in paths.items():
    a,sr=sf.read(path,dtype='float32')
    assert sr==16000 and a.ndim==1 and np.isfinite(a).all()
    audio[i]=a

if mode=='xls':
    from transformers import Wav2Vec2Model
    enc=Wav2Vec2Model.from_pretrained('facebook/wav2vec2-xls-r-300m').cuda().eval()
    feats={}
    with torch.no_grad():
        for i,a in audio.items():
            x=torch.tensor(a,device=DEVICE)
            x=(x-x.mean())/(x.std()+1e-7)
            feats[i]=enc(x[None],output_hidden_states=True).hidden_states[16].detach()
    del enc
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,192),nn.GELU(),nn.Dropout(.1))
            self.rnn=nn.GRU(192,128,bidirectional=True,batch_first=True)
            self.fc=nn.Linear(256,len(vocab)+1)
        def forward(self,i):
            return self.fc(self.rnn(self.proj(feats[i]))[0])[0]
    net=Head().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    targets={i:torch.tensor([vocab.index(c)+1 for c in labels[i]],device=DEVICE) for i in train}
    def loss(i):
        z=net(i).log_softmax(-1)
        return nn.functional.ctc_loss(z,targets[i],[len(z)],[len(targets[i])])
    def predict(i):
        return ''.join(vocab[k-1] for k in net(i).argmax(-1).unique_consecutive().tolist() if k)
    epochs,interval=60,5
else:
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    from peft import LoraConfig,get_peft_model
    m=AutoModel(model='FunAudioLLM/Fun-ASR-Nano-2512',hub='hf',trust_remote_code=True,device=DEVICE,disable_update=True)
    net=pt_m=m.model
    tokenizer,frontend=m.kwargs['tokenizer'],m.kwargs['frontend']
    if not torch.cuda.is_bf16_supported():
        net.llm_dtype='fp16'
        net.llm.half()
    net.requires_grad_(False)
    net.audio_adaptor.float().requires_grad_(True)
    net.llm=get_peft_model(net.llm,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],lora_dropout=.05))
    for p in net.llm.parameters():
        if p.requires_grad:
            p.data=p.data.float()
    opt=torch.optim.AdamW([dict(params=net.audio_adaptor.parameters(),lr=4e-5),
        dict(params=[p for p in net.llm.parameters() if p.requires_grad],lr=8e-5)])
    base_prompt=net.get_prompt([],language=None,itn=True)
    def make_sample_batch(wav_np, target_text, prompt=None):
        wav_t = torch.from_numpy(wav_np.astype(np.float32))
        chatml = pt_m.generate_chatml(base_prompt if prompt is None else prompt, wav_t)
        # Inject ground-truth target into assistant turn
        if isinstance(chatml, dict) and "messages" in chatml:
            msgs = chatml["messages"]
            if msgs and msgs[-1].get("role") == "assistant":
                msgs[-1]["content"] = target_text
            else:
                msgs.append({"role": "assistant", "content": target_text})
        elif isinstance(chatml, list):
            if chatml and isinstance(chatml[-1], dict) and chatml[-1].get("role") == "assistant":
                chatml[-1]["content"] = target_text
            else:
                chatml.append({"role": "assistant", "content": target_text})
        contents = pt_m.data_template(chatml)
        # Double-check assistant field in contents
        if isinstance(contents, dict) and "assistant" in contents:
            contents["assistant"] = [target_text]
        extra_kw = {k: v for k, v in m.kwargs.items() if k not in ("tokenizer", "frontend", "meta_data")}
        out = pt_m.data_load_speech(contents, tokenizer, frontend, meta_data={}, **extra_kw)
        batch = {}
        for k, v in out.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(DEVICE)
            else:
                batch[k] = v
        # Map labels key if needed
        if "labels_ids" not in batch and "labels" in batch:
            batch["labels_ids"] = batch.pop("labels")
        if "labels_ids" in batch and batch["labels_ids"].ndim == 1:
            batch["labels_ids"] = batch["labels_ids"].unsqueeze(0)
        if "attention_mask" not in batch and "input_ids" in batch:
            batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        return batch


    def loss(i):
        b=make_sample_batch(audio[i],labels[i])
        assert norm(tokenizer.decode(b['labels_ids'][b['labels_ids']>=0].tolist())).find(labels[i])>=0
        y=net(**b)
        return y[0] if isinstance(y,tuple) else getattr(y,'loss',y)
    def predict(i):
        r=m.generate(input=[paths[i]],cache={},batch_size=1)
        return norm(rich_transcription_postprocess(r[0]['text'])) if r else ''
    epochs,interval=(period*5,period) if scale else (10,2)

@torch.no_grad()
def evaluate(ids):
    net.eval()
    rows=[]
    for i in ids:
        torch.manual_seed(100+i)
        hyp=predict(i)
        rows.append([i,labels[i],hyp,distance(labels[i],hyp)])
    return dict(cer=sum(r[-1] for r in rows)/sum(len(r[1]) for r in rows),rows=rows)

def save(name,item):
    tmp=out/(name+'.tmp')
    tmp.write_text(json.dumps(item,ensure_ascii=False),encoding='utf8')
    tmp.replace(out/name)

params={k:p for k,p in net.named_parameters() if p.requires_grad}
initial={k:p.detach().cpu().clone() for k,p in params.items()}
history=[]
best=1e9
scaler=torch.amp.GradScaler('cuda',enabled=mode=='fun' and net.llm_dtype=='fp16',init_scale=256)
for ep in range(epochs+1):
    if ep:
        net.train()
        if mode=='fun':
            net.audio_encoder.eval()
        order=train.copy()
        random.shuffle(order)
        for k in range(0,len(order),4):
            opt.zero_grad(set_to_none=True)
            for i in order[k:k+4]:
                v=loss(i)
                assert torch.isfinite(v),i
                scaler.scale(v/4).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            scaler.step(opt)
            scaler.update()
    if ep%interval==0:
        score=evaluate(dev)
        history.append([ep,score])
        if score['cer']<best:
            best=score['cer']
            selected=ep
            state={k:p.detach().cpu().clone() for k,p in params.items()}
        save('dev.json',history)
        print(mode,ep,score['cer'],flush=True)
# Evaluate the held-out set only after the winner has been fixed.
last={k:p.detach().cpu().clone() for k,p in params.items()}
def restore(weights):
    with torch.no_grad():
        for k,p in params.items():
            p.copy_(weights[k])
restore(initial)
baseline=evaluate(test)
restore(state)
result=dict(baseline=baseline,selected=selected,dev=best,test=evaluate(test),train=evaluate(train),vocab=vocab)
torch.save(state,out/'selected_trainable.pt')
restore(last)
result['last_train']=evaluate(train)
if scale:
    result.update(stats, selected_steps=selected*len(train)//4, max_steps=90)
save('result.json',result)
print('DONE',mode,selected,result['test']['cer'])
