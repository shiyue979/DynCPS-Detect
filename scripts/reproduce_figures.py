#!/usr/bin/env python3
"""Draw data-faithful vector versions of Figs. 3–5 from the frozen archive.

Python 3.10+ standard library; outputs portable SVG redraws.
"""
from __future__ import annotations
import argparse
import math
from pathlib import Path
from xml.sax.saxutils import escape
from audit_splits_and_metrics import ROOT, read_csv, require
from reproduce_tables import SITES, METHODS, CONDITIONS, ranking_values

NAVY="#002855"; WINE="#882255"; GRAY="#667085"; GRID="#e3e8ef"; INK="#202630"
SITE_COLORS={"01":NAVY,"02":"#27827b","03":WINE}
METHOD_COLORS={"DynCPS-Detect":NAVY,"GeCo":"#6b7280","GDN":"#b7791f","MLP":"#348777","TabM":WINE}


class SVG:
    def __init__(self,w,h,title):
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',f'<title>{escape(title)}</title>',f'<rect width="{w}" height="{h}" fill="white"/>']
    def line(self,x1,y1,x2,y2,color=INK,width=1,dash=None):
        a=f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" stroke-width="{width}"{a}/>')
    def text(self,x,y,t,size=13,anchor="middle",color=INK,bold=False,rotate=None):
        tr=f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ''
        self.parts.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{"bold" if bold else "normal"}"{tr}>{escape(str(t))}</text>')
    def marker(self,x,y,color,shape="circle",filled=True,r=4.2):
        fill=color if filled else "white"
        if shape=="circle":self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="1.4"/>')
        elif shape=="square":self.parts.append(f'<rect x="{x-r:.3f}" y="{y-r:.3f}" width="{2*r}" height="{2*r}" fill="{fill}" stroke="{color}" stroke-width="1.4"/>')
        elif shape=="diamond":self.parts.append(f'<polygon points="{x:.3f},{y-r:.3f} {x+r:.3f},{y:.3f} {x:.3f},{y+r:.3f} {x-r:.3f},{y:.3f}" fill="{fill}" stroke="{color}" stroke-width="1.4"/>')
        else:self.parts.append(f'<polygon points="{x:.3f},{y-r:.3f} {x-r:.3f},{y+r:.3f} {x+r:.3f},{y+r:.3f}" fill="{fill}" stroke="{color}" stroke-width="1.4"/>')
    def path(self,points,color,width=1.6,dash=None):
        if len(points)<2:return
        d='M '+' L '.join(f'{x:.3f},{y:.3f}' for x,y in points);a=f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{a}/>')
    def save(self,path):
        path.write_text('\n'.join(self.parts+['</svg>'])+'\n',encoding="utf-8")


class Axes:
    def __init__(self,svg,x,y,w,h,xlim,ylim):
        self.s,self.x,self.y,self.w,self.h,self.xlim,self.ylim=svg,x,y,w,h,xlim,ylim
    def px(self,v):return self.x+self.w*(v-self.xlim[0])/(self.xlim[1]-self.xlim[0])
    def py(self,v):return self.y+self.h-self.h*(v-self.ylim[0])/(self.ylim[1]-self.ylim[0])
    def point(self,x,y):return self.px(x),self.py(y)
    def frame(self,xt,yt,xformatter=str,yformatter=str,show_y=True):
        for v in yt:
            p=self.py(v);self.s.line(self.x,p,self.x+self.w,p,GRID,.8)
            if show_y:self.s.text(self.x-8,p+4,yformatter(v),12,"end")
        for v in xt:
            p=self.px(v);self.s.line(p,self.y+self.h,p,self.y+self.h+5,INK,.8);self.s.text(p,self.y+self.h+19,xformatter(v),12)
        self.s.line(self.x,self.y,self.x,self.y+self.h,INK,1)
        self.s.line(self.x,self.y+self.h,self.x+self.w,self.y+self.h,INK,1)
    def horizontal(self,v,c=GRAY,dash="5 4",width=1.2):self.s.line(self.x,self.py(v),self.x+self.w,self.py(v),c,width,dash)
    def vertical(self,v,c=GRAY,dash="5 4",width=1.2):self.s.line(self.px(v),self.y,self.px(v),self.y+self.h,c,width,dash)


def figure3(out):
    rows=read_csv("results/figure_3_paired_replays.csv");require(len(rows)==30,"Figure 3 needs exactly 30 pairs")
    s=SVG(1000,410,"Figure 3: Normal prediction versus sustained attack ranking")
    for i,(col,label) in enumerate((("delta_ap","ΔAP"),("delta_auroc","ΔAUROC"))):
        ax=Axes(s,75+500*i,54,380,260,(0,60),(-.06,.06))
        ax.frame(range(0,61,10),[-.06,-.03,0,.03,.06],str,lambda v:f"{v:.2f}")
        ax.horizontal(0,GRAY,"5 4");s.text(ax.x+ax.w/2,30,f"({'A' if i==0 else 'B'}) Sustained {'average precision' if i==0 else 'AUROC'}",17,bold=True)
        s.text(ax.x-52,ax.y+ax.h/2,label,14,rotate=-90);s.text(ax.x+ax.w/2,ax.y+ax.h+43,"Normal MAE reduction (%)",14)
        for r in rows:
            x,y=ax.point(float(r["mae_reduction_pct"]),float(r[col]));s.marker(x,y,SITE_COLORS[r["site"]],"circle" if r["loss_pct"]=="25" else "square",r["loss_pct"]=="25",4.4)
    y=387
    for x,(site,name) in zip((76,218,380),SITES.items()):s.marker(x,y-4,SITE_COLORS[site]);s.text(x+10,y,f"{site} {name}{'*' if site=='03' else ''}",12,"start")
    s.marker(550,y-4,GRAY,"circle",True);s.text(562,y,"25% block loss",12,"start");s.marker(718,y-4,GRAY,"square",False);s.text(730,y,"75% block loss",12,"start")
    s.text(990,407,"* Rural comparisons are post hoc",10,"end",GRAY)
    s.save(out/"Fig3.svg")


def figure4(out):
    rows=ranking_values();s=SVG(1110,410,"Figure 4: Sustained AUROC under matched receiver delivery conditions")
    labels=["0%","25%","75%","5 s","Jitter"]
    for i,(site,name) in enumerate(SITES.items()):
        ax=Axes(s,72+i*354,54,300,260,(-.3,4.3),(.38,.84))
        ax.frame(range(5),[.4,.5,.6,.7,.8],lambda v:labels[v],lambda v:f"{v:.1f}",i==0)
        ax.horizontal(.5,GRAY,"2 3");ax.vertical(2.5,GRAY,"5 4")
        s.text(ax.x+ax.w/2,30,f"({chr(65+i)}) {site} {name}",17,bold=True)
        if i==0:s.text(22,184,"Sustained AUROC",14,rotate=-90)
        for m,method in METHODS.items():
            vals=[]
            for c in CONDITIONS:
                selected=[r for r in rows if r["site"]==site and r["condition"]==c and r["method"]==method];require(len(selected)==1,f"Fig.4 missing {site}/{method}/{c}");vals.append(selected[0]["auroc"])
            points=[ax.point(j,v) for j,v in enumerate(vals)];col=METHOD_COLORS[method];own=method=="DynCPS-Detect"
            s.path(points[:3],col,2.5 if own else 1.4,None if own else "5 3")
            for x,y in points:s.marker(x,y,col,"circle" if own else "diamond",own,4 if own else 3.3)
        s.text(ax.px(1),ax.y+ax.h+43,"Block loss",13);s.text(ax.px(3.5),ax.y+ax.h+43,"Timing",13)
    for x,method in zip((100,316,468,620,772),METHOD_COLORS):s.line(x,382,x+27,382,METHOD_COLORS[method],2);s.marker(x+13,382,METHOD_COLORS[method]);s.text(x+35,386,method,12,"start")
    s.text(1098,406,"Recorded delivery at 0%; Rural uses local fitting.",10,"end",GRAY)
    s.save(out/"Fig4.svg")


def truth(v):return v.lower() in ("1","1.0","true")


def figure5(out):
    allrows=read_csv("results/figure_5.csv");sust=[r for r in allrows if truth(r["sustained"])];end=max(float(r["from_onset_s"]) for r in sust)
    rows=[r for r in allrows if 0<=float(r["from_onset_s"])<=end];notices=[float(r["from_onset_s"]) for r in rows if truth(r["notice"])];cut=float(rows[0]["A1_cut"]);peak=max(float(r["A1"]) for r in sust if r["A1"] not in ("","nan","NaN"))
    require(len(sust)==820 and len(notices)==4 and round(peak,2)==1.78 and round(cut,2)==3.34,"Fig. 5 archive window mismatch")
    s=SVG(1010,410,"Figure 5: Semiurban DriftOff event 34")
    ax=Axes(s,97,125,870,232,(0,940),(0,4));ax.frame([0,120,300,450,600,750,900],[0,1,2,3,4],str,str);ax.horizontal(cut,WINE,"6 4",1.4);ax.vertical(120,GRAY,"5 4")
    s.text(97,25,"(A) Tier 1 event notifications",16,"start",bold=True); s.line(97,78,967,78,GRID,1)
    for t in notices:
        x=ax.px(t);s.line(x,52,x,78,NAVY,1.8);s.marker(x,52,NAVY,"triangle",True,4);s.text(x,45,f"{t:.2f} s",11)
    s.line(ax.px(120),37,ax.px(120),82,GRAY,1.1,"5 4")
    s.text(97,112,"(B) Tier 2 sustained score",16,"start",bold=True);s.text(28,241,"Sustained score",14,rotate=-90)
    s.text(ax.x+ax.w-6,ax.py(cut)-7,f"Strict threshold = {cut:.2f}",13,"end",WINE)
    s.text(ax.px(120)+8,143,"Sustained evaluation begins",11,"start",GRAY)
    s.text(ax.px(120)+8,164,"Event AUROC = 0.8783; strict activations: 0/820 s",12,"start",NAVY,bold=True)
    path=[]
    for r in rows:
        try:v=float(r["A1"])
        except ValueError:v=float("nan")
        if not math.isfinite(v):s.path(path,NAVY,1.7);path=[];continue
        path.append(ax.point(float(r["from_onset_s"]),v))
    s.path(path,NAVY,1.7);s.text(ax.x+ax.w-8,ax.py(peak)-8,f"Sustained peak = {peak:.2f}",12,"end",NAVY)
    s.text(532,397,"Seconds since attack onset",14);s.save(out/"Fig5.svg")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output-dir",type=Path,default=ROOT/"generated"/"figures");args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    for fn in (figure3,figure4,figure5):fn(args.output_dir);print(f"[OK] Fig{fn.__name__[-1]}.svg")


if __name__=="__main__": main()
