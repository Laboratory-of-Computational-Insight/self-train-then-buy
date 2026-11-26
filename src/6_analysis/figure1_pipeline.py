#!/usr/bin/env python3
"""Figure 1 (evaluation pipeline), matplotlib so we can SEE + iterate. Faithful to the code:
distilled AND agreement are free deployables AND hybrid phase-1 sources; agreement inits from f0;
shared budget is a RESOURCE (not a model). Explicit anchor routing to avoid overlaps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family'] = 'serif'   # match the paper (Times-ish) rather than sans default

fig, ax = plt.subplots(figsize=(16, 6.6))
ax.set_xlim(0, 16.8); ax.set_ylim(0, 7.6); ax.axis('off')
COL = {'res':'#f4f4f4','base':'#efe6f7','free':'#e7effb','paid':'#fdeede','eval':'#e6f4ea','budget':'#fff6e6'}
EDGE = {'res':'#888','base':'#8a5cc0','free':'#3b6fd0','paid':'#e08a2b','eval':'#3a9a55','budget':'#c8922e'}

def box(x,y,w,h,text,kind,bold=False,dashed=False):
    p=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",
                     linewidth=1.3,edgecolor=EDGE[kind],facecolor=COL[kind],zorder=3)
    if dashed: p.set_linestyle((0,(4,2)))
    ax.add_patch(p)
    ax.text(x,y,text,ha='center',va='center',fontsize=9,fontweight='bold' if bold else 'normal',zorder=4)
    return dict(x=x,y=y,w=w,h=h)

def anch(n,s):
    return {'r':(n['x']+n['w']/2,n['y']),'l':(n['x']-n['w']/2,n['y']),
            't':(n['x'],n['y']+n['h']/2),'b':(n['x'],n['y']-n['h']/2)}[s]

def arr(a,sa,b,sb,label='',rad=0.0,color='#555',dashed=False,lpos=(None,None),fs=7.5,lva='center'):
    pa,pb=anch(a,sa),anch(b,sb)
    p=FancyArrowPatch(pa,pb,connectionstyle='arc3,rad=%.2f'%rad,arrowstyle='-|>',
                      mutation_scale=12,linewidth=1.1,color=color,zorder=5,
                      linestyle=(0,(4,2)) if dashed else '-')
    ax.add_patch(p)
    if label:
        lx = lpos[0] if lpos[0] is not None else (pa[0]+pb[0])/2
        ly = lpos[1] if lpos[1] is not None else (pa[1]+pb[1])/2
        ax.text(lx,ly,label,ha='center',va=lva,fontsize=fs,color='#333',zorder=6,
                bbox=dict(boxstyle='round,pad=0.12',fc='white',ec='none',alpha=0.92))

# band labels
for bx,t in [(1.5,'1. Available resources'),(4.6,'2. Base models'),(8.0,'3. Zero-human-label adaptation'),
             (11.6,'4. Buy gold'),(15.0,'5. Evaluate')]:
    ax.text(bx,7.35,t,ha='center',fontsize=8.5,fontweight='bold',color='#444')

BW,BH=2.5,1.15
srcdata=box(1.5,5.3,BW,BH,'Source data\n(labeled)','res')
tgtpool=box(1.5,2.6,BW,BH,'Target pool\n(unlabeled)','res')
bert0  =box(4.6,5.3,BW,BH,'Source-trained\nBERT ($f_0$)','base')
llama  =box(4.6,2.6,BW,BH,'Zero-shot LLaMA\n(10 prompts)','base')
distil =box(8.0,5.3,BW,BH,'Distilled BERT\n(LLaMA labels)','free')
agree  =box(8.0,2.6,BW,BH,'Agreement\nself-trained BERT ($K{=}6$)','free')
labelo =box(11.6,5.7,BW,BH,'Label-only\n(gold only)','paid')          # paid stage: policy / SHARED BUDGET / policy — compact so the free-frontier arc clears the top calmly
budget =box(11.6,3.75,BW,0.9,'Gold budget $B$\n(shared resource)','budget',dashed=True)  # budget BETWEEN the two paid policies -> both gold arrows short & straight
hybrid =box(11.6,1.8,BW,BH,'Hybrid\n(self-train, then buy)','paid')
crit   =box(15.0,3.75,2.9,1.9,'Crossover\nsmallest gold budget $B$\nat which a paid policy\nbeats the best free option','eval',bold=True)

# resources -> base
arr(srcdata,'r',bert0,'l',label='train',lpos=(3.0,5.55))
arr(tgtpool,'r',llama,'l',label='prompt $\\times$10',lpos=(3.0,2.35))
# base -> adaptation. f0 inits BOTH policies; LLaMA labels/filters BOTH (K2,2 => one crossing in the gap).
# EVERY edge labelled; the four labels are pulled to the LEFT (source) end so the crossing stays label-free.
arr(bert0,'r',distil,'l',label='init ($f_0$)',lpos=(6.3,5.5))   # single shared init label, above the arrow (arrow stays visible)
arr(llama,'r',agree,'l',label='agreement filter',lpos=(6.3,2.42))   # aligned to init (f0) at x=6.3
arr(bert0,'r',agree,'t',rad=-0.16)                                # 2nd init edge: label shared above (both from f0)
arr(llama,'r',distil,'b',rad=0.16,label='confident labels',lpos=(6.3,3.62),fs=7)   # aligned to init (f0) at x=6.3
# adaptation -> hybrid (both free policies are phase-1 self-training sources)
arr(distil,'b',hybrid,'l',rad=-0.22,label='pseudo-labels',lpos=(9.45,3.85),fs=7)   # bow right to clear the Agreement box's top-right corner
arr(agree,'r',hybrid,'l',rad=0.06,label='pseudo-labels',lpos=(9.95,1.95),fs=7)
# budget (resource) sits BETWEEN the two paid policies -> gold goes straight UP (Label-only) and straight DOWN (Hybrid); nothing to cross
arr(budget,'t',labelo,'b',color=EDGE['budget'],dashed=True,label='gold',lpos=(11.95,4.66),fs=7)   # aligned x=11.95, centered on the up-arrow (symmetric about budget)
arr(budget,'b',hybrid,'t',color=EDGE['budget'],dashed=True,label='gold',lpos=(11.95,2.84),fs=7)   # aligned x=11.95, centered on the down-arrow
# evaluate : free frontier (reference, over the top) + the two paid policies, every edge labelled
arr(distil,'t',crit,'t',rad=-0.42,label='free frontier (reference)',lpos=(11.5,6.95),fs=7.5)   # label centered on the middle/apex of the arc
arr(labelo,'r',crit,'l',rad=0.05,label='test AUC',lpos=(13.5,5.05),fs=7)
arr(hybrid,'r',crit,'l',rad=-0.05,label='test AUC',lpos=(13.5,2.45),fs=7)

import os
_here=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures'); os.makedirs(_here, exist_ok=True)
png=os.path.join(_here,'fig1_pipeline.png')   # open this in VSCode to view locally (no LaTeX/Overleaf needed)
pdf=os.path.join(_here,'fig1_pipeline.pdf')
plt.savefig(png,dpi=140,bbox_inches='tight')
plt.savefig(pdf,bbox_inches='tight')   # vector PDF for the paper
print('wrote',png,'and',pdf)
