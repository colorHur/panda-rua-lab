"""Build a compact scientific figure directly from the paired audit, with no simulator imports."""
import json
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/"evidence.json").read_text())
panels=data["panels"]
raw,avg,rob='raw','mean','robust'
arms=(raw,avg,rob)
labels=('未校准','均值校准','鲁棒校准')
ink='#142D40'
grey='#536B79'
line='#D7E2E7'
colors=('#A04A32','#365FA8','#007766')
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="980" viewBox="0 0 1420 980">',
   '<title>RUA 主动诊断与在线自校准的配对结果</title>',
   '<g font-family="Noto Sans CJK SC, sans-serif">']
def txt(x,y,v,size=23,c=ink,b=False,anchor='start'):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if b else 400}">{escape(str(v))}</text>')
def box(x,y,w,h,c,r=0):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def dot(x,y,r,c):
    s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

box(0,0,1420,980,'#F1F5F6')
txt(55,50,'RECOVERY LAB    /    7H     •     PANDA    ×    MUJOCO',20,colors[2],True)
txt(55,112,'鲁棒校准降低了偏移估计误差，两种校准方法按时完成数相同',38,ink,True)
txt(55,161,'6 个未见布局，每个布局 8 个故障订单。每组从相同初态独立运行，偏移真值仅用于离线评估。',23,grey)
box(40,193,1340,351,'white',17)
txt(70,243,'01     带偏差的 48 单',27,ink,True)
txt(70,293,'方法',21,grey)
txt(272,293,'偏移估计 MAE  /  mm',21,grey)
for x,v in zip((830,993,1137,1294),('按时完成','空抓订单','求助','平均用时')):
    txt(x,293,v,21,grey,False,'middle')
box(70,312,1278,2,line)
for i,a in enumerate(arms):
    y=355+i*72
    v=data['calibration']['primary'][a]['mae_mm']
    m=panels['primary'][a]
    if i==2:box(57,y-43,1306,65,'#EBF7F4',9)
    txt(70,y,labels[i],25,colors[i],True)
    box(272,y-23,365,22,'#E9EFF3',4)
    box(272,y-23,365*v/8,22,colors[i],4)
    txt(660,y,f'{v:.2f}',26,colors[i],True)
    for x,k in zip((830,993,1137,1294),('success','empty_tasks','request','mean_s')):
        val=f"{m[k]:.2f} s" if k=='mean_s' else str(m[k])
        txt(x,y,val,26,ink,i==2,'middle')
box(40,564,790,341,'white',17)
txt(70,613,'02     一次异常读数最能拉开差距',26,ink,True)
for i,a in enumerate((avg,rob)):
    dot(82+i*154,651,7,colors[i+1])
    txt(98+i*154,658,labels[i+1],20,grey)
txt(790,658,'各 16 单  ·  MAE / mm',20,grey,False,'end')
for i,(k,label) in enumerate(zip(('minus','plus','spike'),('固定 −8 mm','固定 +8 mm','含一次离群值'))):
    y=706+i*73
    txt(70,y+10,label,22,ink,True)
    for j,a in enumerate((avg,rob)):
        v=data['strata']['condition'][k][a]['calibration']['mae_mm']
        w=70*v
        top=y+24*j-17
        box(255,top,w,14,colors[j+1],3)
        txt(270+w,top+15,f'{v:.2f}',20,colors[j+1],True)
box(850,564,530,341,'white',17)
txt(880,613,'03     没有偏差时也有代价',26,ink,True)
txt(880,658,'同 48 个故障起点，保留随机噪声',21,grey)
a,b=panels['clean'][raw],panels['clean'][rob]
for i,(label,k) in enumerate((('按时完成','success'),('空抓订单','empty_tasks'),('平均用时','mean_s'))):
    y=722+54*i
    txt(880,y,label,22,ink)
    f=lambda z:f'{z[k]:.2f} s' if k=='mean_s' else str(z[k])
    txt(1135,y,f(a),25,colors[0],True,'middle')
    txt(1210,y,'→',24,grey,True,'middle')
    txt(1291,y,f(b),25,colors[2],True,'middle')
txt(880,882,'未校准 → 鲁棒校准',20,grey)
txt(55,951,'空抓按订单计数。用时从自检结束起计算，包含提前求助。每组误发均为 0，样本量有限。',21,grey)
s.append('</g></svg>')
(ROOT/'results.svg').write_text('\n'.join(s)+'\n')
