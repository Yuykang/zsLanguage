"""Compare shared outputs independent of punctuation and export paired scores."""
import csv, re
from pathlib import Path

root=Path('plan/zsblind20')
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))[1:]
def norm(s):
    return re.sub(r'[^a-zA-Z0-9\u4e00-\u9fff]','',s)
def edits(x,y):
    x,y=norm(x),norm(y)
    d=list(range(len(y)+1))
    for c in x:
        e=[d[0]+1]
        for j,b in enumerate(y):
            e.append(min(d[j+1]+1,e[j]+1,d[j]+(c!=b)))
        d=e
    return d[-1]
def score(rows):
    n=sum(len(norm(r[0])) for r in rows)
    return [(k,n,round(100*k/n,2)) for k in (sum(edits(r[0],r[i]) for r in rows) for i in range(1,len(rows[0])))]
if __name__=='__main__':
    rows=read('盲测逐句对照.csv')
    assert [int(r[0]) for r in rows]==list(range(1,21))
    print(score([r[1:5] for r in rows]))
    for i,j in [(2,3),(2,4),(3,4)]:
        print(i,j,[r[0] for r in rows if norm(r[i])==norm(r[j])])
    with (root/'三模型错误归类.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['编号','提示','Run1','Run7','Run8','不同输出数','共同现象（按提示初评）'])
        notes='找人变拿东西|冷和加衣缺失|少放盐保留，咸丢失|吃饭保留，不用等丢失|睡眠变吸烟|问母亲去向变问钱|回电话变宁波话题|冰箱鸡蛋保留，问法有别|洗衣和穿衣缺失|小时候听话变晚上听歌|记不住变剩菜|见过人变养狗|散步和改变主意缺失|贵变多|安抚意图丢失|下雨和取消出行丢失|保留以为和原来，回家变真假|坏变歪|做完事再找人变午饭|后悔告诉他变大石头'.split('|')
        for r,note in zip(rows,notes,strict=True):
            w.writerow(r[:5]+[len(set(map(norm,r[2:5]))),note])
    print('shared',[r[0] for r in rows if len(set(map(norm,r[2:5])))==1])
