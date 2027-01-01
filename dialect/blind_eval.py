"""Blind inference only. No prompts, references or optimizer."""
import csv
import hashlib
import io
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from opencc import OpenCC
from peft import PeftModel

base = Path("/content/drive/MyDrive/zhongshan_dialect")
run = int(sys.argv[1])
folder = {1: "funasr_nano_v4_run1", 7: "funasr_nano_v5_run7/epoch_01",
          8: "funasr_nano_v5_run8/epoch_04"}[run]
ckpt = base / "checkpoints" / folder
data = (base / "zs_blind20_1230.zip").read_bytes()
assert hashlib.sha256(data).hexdigest() == sys.argv[2].lower()
assert torch.cuda.is_available()
out = base / f"zs_blind20_1230_run{run}.csv"
if out.exists():
    with out.open(encoding="utf-8-sig") as f:
        assert [r["id"] for r in csv.DictReader(f)] == list(map(str, range(1, 21)))
    sys.exit(0)
model = AutoModel(model="FunAudioLLM/Fun-ASR-Nano-2512", hub="hf",
                  trust_remote_code=True, device="cuda:0", disable_update=True)
net = model.model
if not torch.cuda.is_bf16_supported() and getattr(net, "llm_dtype", "bf16") == "bf16":
    net.llm_dtype = "fp16"
    net.llm = net.llm.to(torch.float16)
net.audio_adaptor.float().load_state_dict(torch.load(
    ckpt / "audio_adaptor.pt", map_location="cpu", weights_only=True), strict=True)
net.llm = PeftModel.from_pretrained(net.llm, str(ckpt / "llm_lora"), is_trainable=False)
net.eval()
cc = OpenCC("t2s")
rows = []
with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(io.BytesIO(data)) as z:
    for i in range(1, 21):
        path = Path(temp) / f"b{i:02}.wav"
        path.write_bytes(z.read(path.name))
        torch.manual_seed(42 + i)
        with torch.no_grad():
            result = model.generate(input=[str(path)], cache={}, batch_size=1)
        rows.append((i, cc.convert(rich_transcription_postprocess(result[0]["text"] if result else ""))))
tmp = out.with_suffix(".partial")
with tmp.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "hyp"])
    writer.writerows(rows)
tmp.rename(out)
print("BLIND_OK", run, len(rows))
