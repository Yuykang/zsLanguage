"""Build reference-free inputs locally. Every gloss must have another source."""
import json
from pathlib import Path
from prepare_v5 import merge

root=Path('plan/zsblind20')
data={int(r['audio_file'][9:12]): r['spoken_text'] for r in merge(Path('plan/zs78'))[0] if r['spoken_text']}
# Candidate glosses inferred from the cited bilingual pairs.
glosses=[
 ('man','点、稍微',[9,18,30]),('莫要','不要',[5,31]),('莫','不或没',[4,25,26]),
 ('咯','了',[9,21,36]),('huang','拿',[11,37]),('ji','还',[10,11,234]),
 ('tu','买',[22,28,34]),('到嗯瞬','什么时候',[3,35]),('xi','在或是',[30,37,230]),
 ('下yi','一下',[15,37]),('个nang','这个',[9,29,231]),('外头','外面',[19,33]),
 ('记到','记得',[19,31,230]),('同齐','一起',[24,237]),('几久','多久',[234]),
 ('礼拜','周末',[24,239]),('讲','说',[26,29]),('do','做、干',[27,29]),
 ('ge','的',[230]),('mow日','明天',[207]),('么等','了没有',[1]),('莫等','了没有',[12]),
 ('deng','完成体，问句中可指了没有',[15,232]),('个nun','这里',[34]),
 ('落水','下雨',[20]),('啊瞬','的时候',[37]),('锁匙','钥匙',[31])]
def norm(s):
    return ''.join(s.split())
payload=[]
for i,s in data.items():
    entries=[]
    for k,v,ids in glosses:
        assert all(k in norm(data[j]) for j in ids),k
        if k in norm(s) and any(i!=j for j in ids):
            entries.append(k+'='+v)
    payload.append([i,s,'；'.join(entries)])
assert len(payload)==46
print('Covered',sum(bool(r[2]) for r in payload))
(root/'zs_probe1230_inputs.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
cells=[]
def add(s):
    cells.append(dict(cell_type='code',source=s.splitlines(True),outputs=[],execution_count=None,metadata={}))
add("""from google.colab import drive
from pathlib import Path
import subprocess,sys
if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')
venv='/content/zs_probe1230_env'
subprocess.run([sys.executable,'-m','venv','--system-site-packages',venv],check=True)
python=venv+'/bin/python'
subprocess.run([python,'-m','pip','install','-q','qwen-asr','accelerate'],check=True)""")
add('%%writefile /content/zs_probe1230.py\n'+Path('dialect/probe.py').read_text(encoding='utf-8-sig'))
for mode in ['asr','text']:
    add(f"subprocess.run([python,'-u','/content/zs_probe1230.py','{mode}'],check=True)")
nb=dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)
(root/'ZS_probe1230.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
