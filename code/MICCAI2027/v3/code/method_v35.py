"""Render the unit-sphere schematic for Figure 1 of v3.5."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
ink,blue,orange,teal='#17283d','#2662ad','#c24d16','#007866'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titleweight':'bold',
    'axes.titlepad':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a5b2bc',
    'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def save(n):
    target=globals().get('figure_target',root/'figure'/f'v3.5_figure{n}.png')
    fig.savefig(target,dpi=320,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def line(ax,p,q,color=ink,style='-',width=1.5):
    ax.plot(*zip(p,q),style,color=color,lw=width)
def arrow(ax,p,q,color=ink):
    ax.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color=color,lw=2,shrinkA=0,shrinkB=0,mutation_scale=14))
def label(ax,x,y,t,c=ink):
    ax.text(x,y,t,ha='center',va='center',color=c,fontsize=12)
def plane(ax,points,c):
    ax.fill(*zip(*points),facecolor=c+'19',edgecolor=c,lw=1)
def arc(ax,p,t,r,txt):
    a=np.linspace(0,np.deg2rad(t),60)
    ax.plot(p[0]+r*np.cos(a),p[1]+r*np.sin(a),color=ink,lw=1)
    label(ax,p[0]+(r+.35)*np.cos(a[30]),p[1]+(r+.35)*np.sin(a[30]),txt)

fig,axs=plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
for ax,title in zip(axs.flat,['A   Great and small circles','B   Disease normals','C   Path and displacement','D   Pre-corruption ranking']):
    ax.set(xlim=(0,10),ylim=(0,6),aspect='equal')
    ax.set_title(title,loc='left')
    ax.axis('off')
a,b,c,d=axs.flat
def sphere(ax,o,r):
    ax.add_patch(plt.Circle(o,r,fc='#f6f9fc',ec='#9dadbf',lw=1.2))
def point(ax,p,t,dx,dy,col=ink):
    ax.scatter(*p,s=24,color=col,zorder=6)
    label(ax,p[0]+dx,p[1]+dy,t,col)

# Orthographic view of the unit sphere. Global: y=0. Affine local: x=h.
o=np.array([4.35,3.0])
R=2.78
sphere(a,o,R)
h=.60
r=np.sqrt(1-h*h)
proj=np.array([[np.sqrt(3)/2,0,.5],[-.25,np.sqrt(3)/2,np.sqrt(3)/4]])
def view(x,y,z):return o+R*proj@np.array([x,y,z])
t=np.linspace(0,2*np.pi,400)
for xyz,col in [((np.cos(t),0*t,np.sin(t)),blue),((h+0*t,r*np.cos(t),r*np.sin(t)),teal)]:
    poly=(o[:,None]+R*proj@np.array(xyz)).T
    plane(a,poly,col)
    a.plot(*poly.T,color=col,lw=2)
M,B,U=view(h,0,0),view(h,0,r),view(h,-r,0)
line(a,view(h,0,-r),B,ink,'--',1)
arrow(a,o,view(1,0,0),blue)
line(a,U,B,orange,':',2)
for p,s,dx,dy in [(o,'O',-.27,.24),(M,r'$\mu_I$',0,-.46),(view(1,0,0),r'$r_I$',.34,0),(U,r'$u_i$',.35,-.05),(B,r'$b_c$',.35,.2)]:
    point(a,p,s,dx,dy)
for i,(txt,col) in enumerate([('Global',blue),('Local',teal),('Chord',orange)]):
    y=5.65-.68*i
    line(a,(7.8,y),(8.4,y),col,':' if i==2 else '-',2)
    a.text(8.55,y,txt,va='center',color=col,fontsize=11)
plane(b,[(.2,.45),(8.5,.45),(9.8,1.94),(1.5,1.94)],teal)
for i,(x,t,col) in enumerate([(1,28,blue),(6,70,orange)],1):
    p=(x,1.2)
    q=(x+4*np.cos(np.deg2rad(t)),1.2+4*np.sin(np.deg2rad(t)))
    foot=(q[0],1.2)
    arrow(b,p,q,col);arrow(b,p,foot,teal);line(b,foot,q,col,'--',1)
    arc(b,p,t,1.25 if i==1 else .85,rf'$\phi_{i}$')
    label(b,q[0],q[1]+.46,rf'$\hat w_{i}$',col)
    label(b,(x+foot[0])/2,.68,rf'$\cos\phi_{i}$',teal)
# A discrete normalized trajectory, shown in orthographic projection.
center=np.array([2.48,3.15])
sphere(c,center,2.34)
t=np.linspace(0,1,21)
theta=np.deg2rad(212-191*t)
lat=.32+.69*np.sin(np.pi*t)**2
xyz=np.stack([np.cos(lat)*np.cos(theta),np.cos(lat)*np.sin(theta),np.sin(lat)])
assert np.allclose(np.linalg.norm(xyz,axis=0),1)
xy=center[:,None]+2.34*xyz[:2]
start,k,end=xy[:,0],xy[:,12],xy[:,-1]
target=center+2.34*np.array([.78,-.55])
line(c,start,target,orange,':',2)
c.plot(*xy,'o',ms=3.7,color=blue)
arrow(c,start,k)
point(c,start,r'$u_i$',0,-.44)
point(c,k,r'$u_{i,k}^a$',-.44,.55,blue)
point(c,end,r'$u_{i,T}^a$',.51,.31,blue)
point(c,target,r'$b_c$',-.02,-.46,orange)
label(c,1.82,2.95,r'$\Delta u$')
p,h,q=(5.38,1.65),(8.62,1.65),(8.62,4.55)
plane(c,[(4.96,1.08),(9.04,1.08),(9.75,2.22),(5.67,2.22)],teal)
arrow(c,p,h,teal);arrow(c,h,q,orange);arrow(c,p,q)
arc(c,p,np.degrees(np.arctan2(2.9,3.24)),1.18,r'$\eta$')
label(c,7,.7,r'$\Delta u_\parallel$',teal)
label(c,9.34,3.2,r'$\Delta u_\perp$',orange)
label(c,6.54,3.47,r'$\Delta u$')
for x,title,txt,col in [(2.35,'Clean + reference',r'$u_i,\ \mu_I,\ b_c\ \to\ P_{i,c}^L$',teal),(7.65,'Prompt ensemble',r'$t^+,\ t^-\ \to\ \hat w_d$',blue)]:
    label(d,x,5.25,title,col);label(d,x,4.37,txt,col)
    arrow(d,(x,3.95),(4 if x<5 else 6,3.15),col)
label(d,5,2.53,r'$S^L_{c,d}=\sqrt{\frac{1}{N}\sum_i\|\Pi_{P^L_{i,c}}\hat w_d\|^2}$')
arrow(d,(5,1.8),(5,1.04))
label(d,5,.55,'Rank diseases by decreasing score')
save(1)
