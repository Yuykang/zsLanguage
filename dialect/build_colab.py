from pathlib import Path
import json
root=Path(__file__).parent
cells=[]
def cell(source):
    cells.append(dict(cell_type="code",source=source.splitlines(True),outputs=[],execution_count=None,metadata={}))
cell("""%pip -q install 'funasr==1.4.29' 'transformers==5.24.1' 'peft==0.22.0' opencc-python-reimplemented
from google.colab import drive
from pathlib import Path
import sys,subprocess,json
if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')
base=Path('/content/drive/MyDrive/zhongshan_dialect')
""")
cell((root/'prepare_v5.py').read_text(encoding='utf-8-sig')+'''
import soundfile as sf, numpy as np, pandas as pd
rows,dev=merge(base)
df=pd.DataFrame(rows)
df["is_dev"]=df.audio_file.isin(dev)
for name in df.audio_file:
    y,sr=sf.read(base/name)
    assert sr==16000 and y.ndim==1 and len(y)>0 and np.isfinite(y).all() and np.any(y),name
meta=Path('/content/zs_v5_merged.csv')
df.to_csv(meta,index=False)
print("音频检查通过",len(df),"内部验证",len(dev))
''')
cell('%%writefile /content/zs_train_v5.py\n'+(root/'train_v5.py').read_text(encoding="utf8"))
cell('''for run in (7,8):
    subprocess.run([sys.executable,"-u","/content/zs_train_v5.py",str(run),str(meta)],check=True)
    result=json.loads((base/f"checkpoints/funasr_nano_v5_run{run}/result.json").read_text())
    print(run,result["selected_epoch"],result["val_same_cer"])
''')
(root/'Zhongshan_Run7_Run8.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator="GPU",kernelspec=dict(name="python3",display_name="Python 3",language="python")),cells=cells),ensure_ascii=False),encoding="utf8")
