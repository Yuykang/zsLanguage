from pathlib import Path
import json,sys
scale='--scale' in sys.argv
root=Path(__file__).parent
cells=[]
def add(s):
    cells.append(dict(cell_type='code',source=s.splitlines(True),outputs=[],execution_count=None,metadata={}))
add("""import subprocess,sys
from pathlib import Path
from google.colab import drive
subprocess.run(['nvidia-smi','-L'],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','funasr==1.4.29','transformers==5.24.1','peft==0.22.0','opencc-python-reimplemented','soundfile'],check=True)
if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')
""")
for script in ('spoken_split','scale_split','spoken9'):
    add('%%writefile /content/'+script+'.py\n'+(root/(script+'.py')).read_text(encoding='utf-8-sig'))
if scale:
    for size in (12,24,36):
        add(f"subprocess.run([sys.executable,'-u','/content/spoken9.py','fun','{size}'],check=True)")
for mode in (() if scale else ('xls','fun')):
    add(f"subprocess.run([sys.executable,'-u','/content/spoken9.py','{mode}'],check=True)")
nb=dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)
Path('plan/ZS_spoken10.ipynb' if scale else 'plan/ZS_spoken9.ipynb').write_text(json.dumps(nb,ensure_ascii=False),encoding='utf8')
