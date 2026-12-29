import numpy as np, pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
pv.OFF_SCREEN=True
BL='#1F5FA8';OR='#E07A1F';PU='#6A2C91'
cm=LinearSegmentedColormap.from_list('d',['#0B2F66','#1F5FA8','#7FB0DE','#F4F4F2','#F5B27A','#E07A1F','#8F3D05'],N=512)
def plot(w=1900,h=1500):
    p=pv.Plotter(window_size=(w,h),lighting='none'); p.set_background('white')
    for pos,i in (((5,-8,10),.65),((-8,-5,6),.35),((0,9,8),.2)): p.add_light(pv.Light(position=pos,intensity=i,light_type='scene light'))
    p.enable_anti_aliasing('ssaa'); return p
def shot(p,name,pos,foc,sc):
    p.camera_position=[pos,foc,(0,0,1)]; p.camera.parallel_projection=True; p.camera.parallel_scale=sc
    p.screenshot('figures/img/t.png',transparent_background=True); p.close()
    im=Image.open('figures/img/t.png'); bg=Image.new('RGB',im.size,'white'); bg.paste(im,mask=im.split()[3]); bg.save(f'figures/img/{name}.png',dpi=(600,600))
def surf(p,X,Y,Z,step,val=None,color=None,op=1.,clim=None,off=.006,lw='#33475C'):
    g=pv.StructuredGrid(X,Y,Z); kw=dict(smooth_shading=True,ambient=.45,diffuse=.6,specular=.15,opacity=op,show_scalar_bar=False)
    if val is not None: g['v']=val.ravel(order='F'); p.add_mesh(g,scalars='v',cmap=cm,clim=clim,**kw)
    else: p.add_mesh(g,color=color,**kw)
    n=X.shape[0]
    for i in range(0,n,step):
        for P in (np.c_[X[i],Y[i],Z[i]],np.c_[X[:,i],Y[:,i],Z[:,i]]):
            p.add_mesh(pv.lines_from_points(P+[0,0,off]).tube(radius=.006),color=lw,opacity=.55*op)
# Figure 3
d=np.load('data/cone.npz'); X,Y,l=d['X'],d['Y'],d['lam']
def disc(p,Z,val=None,color=None,op=1.,clim=None,lift=.004):
    g=pv.StructuredGrid(X,Y,Z); kw=dict(smooth_shading=True,ambient=.45,diffuse=.6,specular=.15,opacity=op,show_scalar_bar=False)
    if val is not None: g['v']=val.ravel(order='F'); p.add_mesh(g,scalars='v',cmap=cm,clim=clim,**kw)
    else: p.add_mesh(g,color=color,**kw)
    n,nf=X.shape
    for i in list(range(0,n,20)): p.add_mesh(pv.lines_from_points(np.c_[X[i],Y[i],Z[i]+lift]).tube(radius=.006),color='#5A6B7C')
    for j in range(0,nf-1,15): p.add_mesh(pv.lines_from_points(np.c_[X[:,j],Y[:,j],Z[:,j]+lift]).tube(radius=.004),color='#7C8B9A')
p=plot(); disc(p,-.75*l,color='#5E93CB'); disc(p,.75*l,color='#F0B27A',op=.9); shot(p,'cone0',(5,-9,3.2),(0,0,0),2.05)
mx=max(abs(d[n]).max() for n in ('B','da','lag')); print('max curvature',mx,[(n,d[n].min(),d[n].max()) for n in ('B','da','lag')])
for n in ('B','da','lag'):
    p=plot(); disc(p,.75*d[n],val=d[n],clim=(-1.4,1.4)); shot(p,'cone_'+n,(5,-9,5.4),(0,0,.2),1.75)
# Figure 4
t=np.load('data/traj.npz'); A,B,C=t['A'],t['B'],t['C']
r=np.linspace(1e-4,1.6,140); f=np.linspace(0,2*np.pi,241); R,F=np.meshgrid(r,f,indexing='ij')
V=lambda r:.9*(-np.sqrt(r*r+1)+.75*r*r+1)
def polar(p,Zf,**k):
    g=pv.StructuredGrid(R*np.cos(F),R*np.sin(F),Zf(R)); val=k.pop('val',None); kw=dict(smooth_shading=True,ambient=.5,diffuse=.55,specular=.12,show_scalar_bar=False)
    if val is not None: g['v']=val.ravel(order='F'); p.add_mesh(g,scalars='v',cmap=cm,clim=k['clim'],**kw)
    else: p.add_mesh(g,color='#E3EAF1',**kw)
    for q in (.4,.8,1.2,1.6): p.add_mesh(pv.lines_from_points(np.c_[q*np.cos(f),q*np.sin(f),0*f+Zf(q)+.004]).tube(radius=.005),color='#7C93AA')
    for a in np.arange(12)*np.pi/6: p.add_mesh(pv.lines_from_points(np.c_[r*np.cos(a),r*np.sin(a),Zf(r)+.004]).tube(radius=.003),color='#9FB2C5')
def path(p,P,Zf,c,rad,lift,sel=slice(None)):
    q=np.c_[P,Zf(np.linalg.norm(P,axis=1))+lift]; p.add_mesh(pv.lines_from_points(q[sel]).tube(radius=rad,n_sides=20),color=c,smooth_shading=True,ambient=.35,specular=.4)
    p.add_mesh(pv.Sphere(radius=.055,center=q[-1]),color=c,smooth_shading=True,ambient=.35,specular=.5)
def start(p,Zf,l): p.add_mesh(pv.Sphere(radius=.06,center=(*A[0],Zf(np.linalg.norm(A[0]))+l)),color='#111111',smooth_shading=True,specular=.6)
p=plot(1900,1700); polar(p,V); path(p,A,V,BL,.024,.03); path(p,B,V,OR,.024,.03); start(p,V,.03); shot(p,'tr_a',(2.5,-6,9.5),(0,0,.42),1.72)
import sys; sys.path.insert(0,'code'); import nuclear_paths as Q
om=np.array([Q.Om(np.array([x+1e-6,0.]),1.) for x in r]); print('Omega range',om.min(),om.max())
Zo=lambda q:.16*np.interp(q,r,om)
p=plot(1900,1700); polar(p,Zo,val=np.repeat(om[:,None],len(f),1),clim=(-3.3,3.3)); path(p,A,Zo,BL,.034,.035)
q=np.c_[C,Zo(np.linalg.norm(C,axis=1))+.075]
for i in range(0,len(q)-60,130): p.add_mesh(pv.lines_from_points(q[i:i+65]).tube(radius=.026,n_sides=20),color='#F6D55C',smooth_shading=True,ambient=.45)
start(p,Zo,.05); shot(p,'tr_b',(2.5,-6,9.5),(0,0,-.1),1.72)
