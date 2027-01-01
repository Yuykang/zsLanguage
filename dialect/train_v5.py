import sys
run=int(sys.argv[1])
assert run in (7,8)
import os, re, gc, math, time, copy, random, unicodedata
import numpy as np
import pandas as pd
import librosa
import torch
from opencc import OpenCC
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from pathlib import Path
import json, hashlib, uuid
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

random.seed(42); np.random.seed(42); torch.manual_seed(42)

BASE = "/content/drive/MyDrive/zhongshan_dialect"
META_V4 = sys.argv[2]
INIT_DIR = Path(BASE) / "checkpoints/funasr_nano_v4_run1"
SAVE_DIR = Path(BASE)/f"checkpoints/funasr_nano_v5_run{run}"
assert INIT_DIR.is_dir()
if (SAVE_DIR/"result.json").exists():
    print((SAVE_DIR/"result.json").read_text())
    raise SystemExit(0)
assert torch.cuda.is_available(), "需要 GPU runtime"
DEVICE = "cuda:0"
print(torch.cuda.get_device_name(0), torch.__version__)
cc = OpenCC("t2s")

def resolve_audio(p):
    p = str(p)
    if os.path.isfile(p): return p
    for cand in (os.path.join(BASE, p), os.path.join(BASE, "clips", os.path.basename(p))):
        if os.path.isfile(cand): return cand
    raise FileNotFoundError(p)

def norm(s):
    s = re.sub(r"<\|[^|]*\|>", "", str(s))
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\s\u3000]+", "", s)
    s = re.sub(r"[，。！？、；：,.!?;:\"'“”‘’（）()《》〈〉\[\]【】…—\-~·]", "", s)
    return s

def edit(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


df=pd.read_csv(META_V4)
train_pool=df[(df.speaker=="me") & (df.split=="train")]
dev_df=train_pool[train_pool.is_dev].reset_index(drop=True)
train_df=train_pool[~train_pool.is_dev].reset_index(drop=True)
assert set(dev_df.audio_file)==set(json.loads((Path(BASE)/"checkpoints/funasr_nano_v4_self_run6_dual_task24_w025/config.json").read_text())["dev"])
exam_df=df[(df.speaker=="me") & (df.split=="val_same")].copy().reset_index(drop=True)
assert (len(train_df),len(dev_df),len(exam_df))==(271,14,15)
sets=[set(x.audio_file) for x in (train_df,dev_df,exam_df)]
assert not any(sets[i] & sets[j] for i,j in ((0,1),(0,2),(1,2)))
# Fixed main data and random seed; the 2 pilot holdout labels are never used in the auxiliary branch.
AUX_HOLDOUT={"clips/zs_009.wav","clips/zs_014.wav"}
aux_df=train_df[train_df.spoken_text.notna() & (train_df.spoken_text.str.strip()!="") & ~train_df.audio_file.isin(AUX_HOLDOUT)].copy()
assert len(aux_df)==44 and set(aux_df.audio_file).issubset(set(train_df.audio_file))
AUX_WEIGHT=0.25 if run==8 else 0
AUX_PROMPT="按实际发音转写钟山土话（保留汉字和拼音，不翻译成普通话）："
aux_labels={} if run==7 else dict(zip(aux_df.audio_file,aux_df.spoken_text))
print("Auxiliary labelled audio:",list(aux_labels))
EPOCHS=4
GRAD_ACCUM=8
config={"metadata_sha256":hashlib.sha256(Path(META_V4).read_bytes()).hexdigest(),
        "train":list(train_df.audio_file),"dev":list(dev_df.audio_file),"test":list(exam_df.audio_file),
        "epochs":EPOCHS,"grad_accum":GRAD_ACCUM,"lr_adaptor":3e-5,"lr_lora":2e-5,"seed":42,
        "baseline":"funasr_nano_v4_run1","augmentation":"gain/light_noise/mild_speed; no pitch shift",
        "aux_prompt":AUX_PROMPT,"aux_weight":AUX_WEIGHT,"aux_train":list(aux_labels), "aux_holdout":sorted(AUX_HOLDOUT)}
assert len(aux_labels)==(44 if run==8 else 0)
SAVE_DIR.mkdir(exist_ok=True)
config_path=SAVE_DIR/"config.json"
if config_path.exists():
    assert json.loads(config_path.read_text())==config, "训练配置变化，请使用新目录，不能覆盖断点"
else:
    config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2))
print("本人 train/dev/test:",len(train_df),len(dev_df),len(exam_df))
complete=[]
for d in SAVE_DIR.glob("epoch_*"):
    if d.is_dir() and (d/"complete.json").exists():
        info=json.loads((d/"complete.json").read_text())
        assert all((d/p).is_file() for p in ("audio_adaptor.pt","llm_lora/adapter_model.safetensors","trainer.pt","dev_eval.csv"))
        complete.append((int(info["epoch"]),d,info))
complete.sort()
assert [x[0] for x in complete]==list(range(0,len(complete))), "断点不连续，停止检查"
resume=complete[-1] if complete else None
LOAD_DIR=resume[1] if resume else INIT_DIR
assert (LOAD_DIR/"audio_adaptor.pt").exists() and (LOAD_DIR/"llm_lora/adapter_model.safetensors").exists()
print("从权重恢复:", LOAD_DIR)
print("Preloading 16kHz waveforms into RAM...")
wav_cache = {}
for sub in (train_df, dev_df, exam_df):
    for _, r in sub.iterrows():
        p = resolve_audio(r["audio_file"])
        if p not in wav_cache:
            y, _ = librosa.load(p, sr=16000, mono=True)
            wav_cache[p] = y.astype(np.float32)
print(f"Cached {len(wav_cache)} waveforms.")

# 2. Load Fun-ASR-Nano-2512 & configure dtype/LoRA
m = AutoModel(model="FunAudioLLM/Fun-ASR-Nano-2512", hub="hf", trust_remote_code=True, device=DEVICE, disable_update=True)
pt_m = m.model
tokenizer = m.kwargs["tokenizer"]
frontend = m.kwargs["frontend"]
print("Original llm_dtype:", getattr(pt_m, "llm_dtype", None), "| bf16_supported:", torch.cuda.is_bf16_supported())
if not torch.cuda.is_bf16_supported() and getattr(pt_m, "llm_dtype", "bf16") == "bf16":
    pt_m.llm_dtype = "fp16"
    pt_m.llm = pt_m.llm.to(torch.float16)
    print("Switched llm_dtype -> fp16 for T4 compatibility.")

# Freeze everything first
for p in pt_m.parameters():
    p.requires_grad = False

# Unfreeze audio_adaptor (fp32)
pt_m.audio_adaptor = pt_m.audio_adaptor.to(torch.float32)
for p in pt_m.audio_adaptor.parameters():
    p.requires_grad = True

# 恢复上轮的音频适配器及 LoRA，不能重新随机初始化
pt_m.audio_adaptor.load_state_dict(torch.load(LOAD_DIR/"audio_adaptor.pt",map_location="cpu",weights_only=True),strict=True)
pt_m.llm=PeftModel.from_pretrained(pt_m.llm,str(LOAD_DIR/"llm_lora"),is_trainable=True)
# Ensure LoRA trainable params are fp32 for GradScaler
for n, p in pt_m.llm.named_parameters():
    if p.requires_grad:
        p.data = p.data.to(torch.float32)

# Verify compatibility with FunASRNano.forward/inference_prepare: self.llm.model.get_input_embeddings()
assert hasattr(pt_m.llm.model, "get_input_embeddings"), "Missing llm.model.get_input_embeddings!"

adaptor_params = [p for p in pt_m.audio_adaptor.parameters() if p.requires_grad]
lora_params = [p for p in pt_m.llm.parameters() if p.requires_grad]
tot_params = sum(p.numel() for p in pt_m.parameters())
tr_params = sum(p.numel() for p in adaptor_params) + sum(p.numel() for p in lora_params)
print(f"Trainable params: adaptor={sum(p.numel() for p in adaptor_params)/1e6:.2f}M + llm_lora={sum(p.numel() for p in lora_params)/1e6:.2f}M = {tr_params/1e6:.2f}M / {tot_params/1e6:.2f}M ({100*tr_params/tot_params:.2f}%)")

base_prompt = pt_m.get_prompt([], language=None, itn=True)
print("Prompt:", repr(base_prompt))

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

def augment_audio(y, row_idx):
    y=y.copy()
    if random.random()<0.3:
        y=librosa.effects.time_stretch(y,rate=random.choice([0.96,1.04]))
    # 土话声调敏感，取消 pitch_shift
    if random.random()<0.35:
        y=y*(10**(random.uniform(-2,2)/20))
    if random.random()<0.2:
        rms=float(np.sqrt(np.mean(y**2))+1e-6)
        y=y+np.random.randn(len(y)).astype(np.float32)*rms*random.uniform(0.005,0.02)
    return np.clip(y,-1.0,1.0).astype(np.float32)
# === 3. 1-SAMPLE SMOKE TEST (verify labels masking + forward + backward) ===
r0 = train_df.iloc[0]
b0 = make_sample_batch(wav_cache[resolve_audio(r0["audio_file"])], str(r0["meaning_zh"]))
print("Smoke batch keys & shapes:", {k: tuple(v.shape) for k, v in b0.items() if isinstance(v, torch.Tensor)})
lbl = b0["labels_ids"][0]
valid_lbl = lbl[(lbl != -100) & (lbl != -1)]
print("Decoded target labels:", repr(tokenizer.decode(valid_lbl.tolist())))
assert len(valid_lbl) > 0, "Empty valid labels!"
pt_m.train()
pt_m.audio_encoder.eval()
out0 = pt_m(**b0)
loss0 = out0[0] if isinstance(out0, tuple) else (out0.loss if hasattr(out0, "loss") else out0)
print("Smoke forward loss:", float(loss0.item()))
assert torch.isfinite(loss0), "Non-finite smoke loss!"
loss0.backward()
pt_m.zero_grad(set_to_none=True)
print("Main smoke backward PASSED!")
# Validate explicit auxiliary prompt and mixed-script target.
if run==8:
    ar=aux_df[aux_df.spoken_text.str.contains(r"[a-z]",regex=True)].iloc[0]
    ab=make_sample_batch(wav_cache[resolve_audio(ar["audio_file"])],str(ar["spoken_text"]),AUX_PROMPT)
    al=ab["labels_ids"][0]
    av=al[(al!=-100)&(al!=-1)]
    assert norm(str(ar["spoken_text"])) in norm(tokenizer.decode(av.tolist())), "mixed target token round trip failed"
    ao=pt_m(**ab)
    ax=ao[0] if isinstance(ao,tuple) else (ao.loss if hasattr(ao,"loss") else ao)
    assert torch.isfinite(ax)
    ax.backward()
    ag=sum(float(p.grad.detach().abs().sum()) for p in adaptor_params+lora_params if p.grad is not None)
    assert math.isfinite(ag) and ag>0, "auxiliary gradient failed"
    print("AUX_SMOKE_OK",repr(tokenizer.decode(av.tolist())),float(ax.item()),ag,flush=True)
    pt_m.zero_grad(set_to_none=True)
    del ax,ao,ab
pt_m.eval()
with torch.no_grad():
    _g = m.generate(input=[resolve_audio(dev_df.iloc[0]["audio_file"])], cache={}, batch_size=1)
    print("Smoke generate:", repr(_g[0]["text"] if _g else ""))
print("SMOKE16_" + "OK")


@torch.no_grad()
def evaluate_set(sub_df,tag):
    pt_m.eval()
    rows=[]
    for _,r in sub_df.iterrows():
        wav=resolve_audio(r["audio_file"])
        res=m.generate(input=[wav],cache={},batch_size=1)
        hyp=cc.convert(rich_transcription_postprocess(res[0]["text"] if res else ""))
        ref=str(r["meaning_zh"])
        nc=len(norm(ref)); ed=edit(norm(hyp),norm(ref))
        rows.append(dict(tag=tag,audio=os.path.basename(wav),ref=ref,hyp=hyp,edits=ed,ref_chars=nc,cer=ed/max(nc,1)))
    edf=pd.DataFrame(rows)
    err=int(edf.edits.sum()); chars=int(edf.ref_chars.sum())
    cer=err/max(chars,1)
    print(f"[{tag}] CER={cer:.2%} ({err}/{chars})",flush=True)
    return edf,cer
@torch.no_grad()
def eval_dev_loss():
    pt_m.eval()
    losses = []
    for _, r in dev_df.iterrows():
        b = make_sample_batch(wav_cache[resolve_audio(r["audio_file"])], str(r["meaning_zh"]))
        out = pt_m(**b)
        l = out[0] if isinstance(out, tuple) else (out.loss if hasattr(out, "loss") else out)
        losses.append(float(l.item()))
    return float(np.mean(losses))

optimizer = torch.optim.AdamW([
    {"params": adaptor_params, "lr": 3e-5, "weight_decay": 0.01},
    {"params": lora_params,    "lr": 2e-5, "weight_decay": 0.01},
])
total_opt_steps = math.ceil(len(train_df) / GRAD_ACCUM) * EPOCHS
warmup_steps = max(5, int(0.05 * total_opt_steps))
def lr_lambda(step):
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler = torch.amp.GradScaler("cuda", enabled=(pt_m.llm_dtype == "fp16"))


def save_epoch(ep,dev_loss,dev_cer,dev_edf,train_loss):
    # 完整文件全部写完后才创建完成标记。中断时自动忽略未完成目录。
    final=SAVE_DIR/f"epoch_{ep:02d}"
    assert not (final/"complete.json").exists(), f"已完成的断点禁止覆盖: {final}"
    work=SAVE_DIR/f".partial_{ep:02d}_{uuid.uuid4().hex[:8]}"
    work.mkdir()
    torch.save(pt_m.audio_adaptor.state_dict(), work/"audio_adaptor.pt")
    pt_m.llm.save_pretrained(str(work/"llm_lora"))
    trainer={"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
             "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),
             "cuda_rng":torch.cuda.get_rng_state_all()}
    torch.save(trainer,work/"trainer.pt")
    dev_edf.to_csv(work/"dev_eval.csv",index=False,encoding="utf-8-sig")
    info={"epoch":ep,"dev_loss":float(dev_loss),"dev_cer":float(dev_cer),"train_loss":float(train_loss) if train_loss is not None else None}
    if final.exists():
        final.rename(SAVE_DIR/f".incomplete_{ep:02d}_{uuid.uuid4().hex[:8]}")
    work.rename(final)
    marker=final/"complete.json"
    marker.write_text(json.dumps(info,ensure_ascii=False,indent=2))
    complete.append((ep,final,info))
    print("已保存完整断点",final,flush=True)

if resume:
    # 仅从本 Notebook 在用户私有目录内生成的自己训练状态恢复
    state=torch.load(resume[1]/"trainer.pt",map_location="cpu",weights_only=False)
    optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"]); torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    start_ep=resume[0]+1
    del state
else:
    dl=eval_dev_loss()
    edf,cer=evaluate_set(dev_df,f"run{run}_ep0_old_best_dev")
    save_epoch(0,dl,cer,edf,None)
    start_ep=1

t_start=time.time()
for ep in range(start_ep, EPOCHS + 1):
    pt_m.train()
    pt_m.audio_encoder.eval()  # keep frozen encoder BN/dropout in eval mode
    order = list(range(len(train_df)))
    random.shuffle(order)
    ep_losses = []
    aux_losses=[]
    optimizer.zero_grad(set_to_none=True)

    for step_i, idx in enumerate(order, 1):
        r = train_df.iloc[idx]
        y = augment_audio(wav_cache[resolve_audio(r["audio_file"])], idx)
        txt = str(r["meaning_zh"])
        batch = make_sample_batch(y, txt)
        out = pt_m(**batch)
        loss = out[0] if isinstance(out, tuple) else (out.loss if hasattr(out, "loss") else out)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at ep{ep} step {step_i}; previous complete epoch preserved")
        ep_losses.append(float(loss.item()))
        group_size=min(GRAD_ACCUM,len(order)-((step_i-1)//GRAD_ACCUM)*GRAD_ACCUM)
        scaler.scale(loss / group_size).backward()
        # Same main batch order, same optimizer steps; extra loss only for 44 annotated training samples.
        if r["audio_file"] in aux_labels:
            aux_batch=make_sample_batch(y, str(aux_labels[r["audio_file"]]), AUX_PROMPT)
            aux_out=pt_m(**aux_batch)
            aux_loss=aux_out[0] if isinstance(aux_out,tuple) else (aux_out.loss if hasattr(aux_out,"loss") else aux_out)
            if not torch.isfinite(aux_loss):
                raise RuntimeError(f"Non-finite auxiliary loss at ep{ep} step {step_i}")
            aux_losses.append(float(aux_loss.item()))
            scaler.scale(AUX_WEIGHT*aux_loss/group_size).backward()
            del aux_batch,aux_out,aux_loss

        if step_i % GRAD_ACCUM == 0 or step_i == len(order):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adaptor_params + lora_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

    assert len(aux_losses)==len(aux_labels), len(aux_losses)
    if aux_losses: print(f"AUX loss epoch {ep}: {np.mean(aux_losses):.4f} (44 labelled samples)",flush=True)
    dev_l = eval_dev_loss()
    print(f"Epoch {ep}/{EPOCHS} ({time.time()-t_start:.0f}s) | train_loss={np.mean(ep_losses):.4f} | dev_loss={dev_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")


    dev_edf,dev_cer=evaluate_set(dev_df,f"run{run}_ep{ep}_dev")
    save_epoch(ep,dev_l,dev_cer,dev_edf,float(np.mean(ep_losses)))

# 仅用 14 条 dev 选最优，ep0 是上一轮最佳模型。15 条历史同人考卷只在最后评分。
best_ep,best_path,best_info=min(complete,key=lambda x:(x[2]["dev_cer"],x[2]["dev_loss"],x[0]))
print("选定",best_ep,best_info,flush=True)
pt_m.audio_adaptor.load_state_dict(torch.load(best_path/"audio_adaptor.pt",map_location="cpu",weights_only=True),strict=True)
set_peft_model_state_dict(pt_m.llm,load_file(str(best_path/"llm_lora/adapter_model.safetensors")),adapter_name="default")
test_path=SAVE_DIR/"eval_val_same_final.csv"
test_tag=f"run{run}_selected_ep{best_ep}_val_same"
if test_path.exists():
    test_edf=pd.read_csv(test_path, keep_default_na=False)
    assert test_edf.tag.tolist()==[test_tag]*15
    assert test_edf.audio.tolist()==[Path(x).name for x in config["test"]]
    test_cer=int(test_edf.edits.sum())/int(test_edf.ref_chars.sum())
else:
    test_edf,test_cer=evaluate_set(exam_df,test_tag)
    tmp=SAVE_DIR/f".eval_{uuid.uuid4().hex}.csv"
    test_edf.to_csv(tmp,index=False,encoding="utf-8-sig")
    tmp.rename(test_path)
assert len(test_edf)==15 and int(test_edf.ref_chars.sum())==199
print(test_edf[["audio","ref","hyp","edits"]].to_string(index=False),flush=True)
result={"selected_epoch":best_ep,"selected_checkpoint":str(best_path),"dev_cer":best_info["dev_cer"],
        "val_same_cer":test_cer,"historical_run1_val_same_cer":131/199,
        "run1_reloaded_run2_run3_ep0_cer":130/199,"edits":int(test_edf.edits.sum()),"ref_chars":int(test_edf.ref_chars.sum()),
        "selection":["dev_cer","dev_loss","epoch"],"epochs_log":[x[2] for x in complete],
        "finished_epochs":len(complete)-1,"aux_train_count":len(aux_labels), "aux_weight":AUX_WEIGHT,"primary_task":"Mandarin meaning"}
tmp=SAVE_DIR/f".summary_{uuid.uuid4().hex}.json"
tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
tmp.rename(SAVE_DIR/"result.json")
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
print(f"RUN{run}_COMPLETE",flush=True)

