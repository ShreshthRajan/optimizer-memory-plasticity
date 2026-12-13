import re, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
import os
D=os.path.dirname(os.path.abspath(__file__)); OUTF=os.environ.get("FRAMES","/tmp/p240-25ef/demo/frames")
arms=[("adam_b0.9","Adam","#c0503d"),("adam_b0.9_redo","ReDo","#2f5fa3"),("adam_b0.9_redo_frev0.3","ReDo + floor","#4f8a43")]
ev=[]; 
for c,n,col in arms:
    for line in open(f"{D}/{c}.log"):
        m=re.match(r"\[\s*([\d.]+)s\] (\S+) task\s+(\d+)/40\s+accuracy ([\d.]+)\s+dead units (\d+)%",line)
        if m: ev.append((float(m[1]),c,int(m[3]),float(m[4]),int(m[5]),line.rstrip()))
ev.sort()
T=ev[-1][0]; SPEED=2.0; FPS=10; HOLD=4.0
nfr=int((T/SPEED+HOLD)*FPS)+1
geo=font_manager.FontProperties(fname="/System/Library/Fonts/Supplemental/Georgia Bold.ttf")
geor=font_manager.FontProperties(fname="/System/Library/Fonts/Supplemental/Georgia.ttf")
cmds=["$ python exp9_plasticity_benchmark.py --cond adam_b0.9 --lr 3e-4 --live &",
      "$ python exp9_plasticity_benchmark.py --cond adam_b0.9_redo --lr 3e-4 --live &",
      "$ python exp9_plasticity_benchmark.py --cond adam_b0.9_redo_frev0.3 --lr 3e-4 --live &"]
for f in range(nfr):
    t=min(f/FPS*SPEED,T)
    seen=[e for e in ev if e[0]<=t]
    fig=plt.figure(figsize=(19.2,10.8),dpi=100); fig.patch.set_facecolor("white")
    fig.add_artist(plt.Rectangle((0,0.987),1,0.013,color="#a51c30",transform=fig.transFigure))
    fig.add_artist(plt.Rectangle((0,0),1,0.013,color="#a51c30",transform=fig.transFigure))
    fig.text(0.057,0.9,"Live run: Adam, ReDo, and ReDo + floor",fontproperties=geo,fontsize=40,color="#13213c")
    fig.text(0.057,0.835,"Each task gives the same 2,000 MNIST images new random labels. ReDo revives dead units; the floor keeps v of revived weights from starting at zero.",fontproperties=geor,fontsize=19,color="#5a6070")
    fig.add_artist(plt.Line2D([0.057,0.943],[0.865,0.865],color="#a51c30",lw=3,transform=fig.transFigure))
    term=fig.add_axes([0.057,0.15,0.43,0.65]); term.set_facecolor("#1f2430"); term.set_xticks([]); term.set_yticks([])
    for s_ in term.spines.values(): s_.set_visible(False)
    lines=cmds+[e[5].replace("adam_b0.9_redo_frev0.3","redo+floor").replace("adam_b0.9_redo","redo      ").replace("adam_b0.9","adam      ") for e in seen]
    lines=lines[-22:]
    for i,l in enumerate(lines):
        col="#9fd39f" if l.startswith("$") else "#e6e6e6"
        term.text(0.02,0.96-i*0.044,l,family="Menlo",fontsize=11.5,color=col,va="top",transform=term.transAxes)
    ax=fig.add_axes([0.56,0.22,0.38,0.55])
    for c,n,col in arms:
        pts=[(e[2],e[3]) for e in seen if e[1]==c]
        if pts:
            x,y=zip(*pts); ax.plot(x,y,"-",color=col,lw=3,label=n); ax.plot(x[-1],y[-1],"o",color=col,ms=9)
    ax.axhline(0.1,color="#8a8f99",ls=":",lw=1.5)
    ax.set(xlim=(0,41),ylim=(0,1)); ax.set_xlabel("task",fontsize=20); ax.set_ylabel("accuracy at end of task",fontsize=20)
    ax.tick_params(labelsize=17); ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,fontsize=19,loc="lower left")
    fig.text(0.5,0.075,f"Recorded on a laptop CPU: MLP-256, random-label MNIST, learning rate 3e-4, played at {SPEED:g}x  (t = {t:4.0f} s)",fontproperties=geor,fontsize=24,color="#5a6070",ha="center")
    fig.savefig(f"{OUTF}/f{f:04d}.png"); plt.close(fig)
print(nfr)
