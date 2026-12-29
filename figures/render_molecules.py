import numpy as np, pyvista as pv
from PIL import Image
pv.OFF_SCREEN=True
def go(name,R,e1,e2,rad,col,rot=0,scale=.5,ps=1.75,arrow=False):
    c,s_=np.cos(rot),np.sin(rot); Q=np.array([[c,-s_,0],[s_,c,0],[0,0,1]]); R=R@Q.T; e1=e1@Q.T; e2=e2@Q.T; n=len(R)
    s=scale/max(np.linalg.norm(e1,axis=1).max(),np.linalg.norm(e2,axis=1).max()); R=R-R.mean(0)
    p=pv.Plotter(window_size=(1200,1200),lighting='none'); p.set_background('white')
    for pos,I in (((5,-8,10),.7),((-8,-5,6),.35),((0,9,8),.2)): p.add_light(pv.Light(position=pos,intensity=I,light_type='scene light'))
    p.enable_anti_aliasing('ssaa')
    for k in range(n):
        p.add_mesh(pv.Sphere(radius=rad[k],center=R[k],theta_resolution=90,phi_resolution=90),color=col[k],specular=.5,specular_power=25,smooth_shading=True,ambient=.3)
        if k:
            v=R[k]-R[0]; p.add_mesh(pv.Cylinder(center=(R[k]+R[0])/2,direction=v,radius=.06,height=np.linalg.norm(v)),color='#B9C2CC',smooth_shading=True,ambient=.3)
            t=np.linspace(0,2*np.pi,200); P=R[k]+s*(np.outer(np.cos(t),e1[k])+np.outer(np.sin(t),e2[k])); p.add_mesh(pv.lines_from_points(P).tube(radius=.028),color='#6A2C91',ambient=.35,smooth_shading=True)
            for q in (30,130): p.add_mesh(pv.Cone(center=P[q],direction=P[q+3]-P[q-3],height=.19,radius=.08,resolution=40),color='#6A2C91',ambient=.35)
    if arrow: p.add_mesh(pv.Arrow(start=(-1.75,0,-1.),direction=(0,0,1),scale=2.1,shaft_radius=.022,tip_radius=.06,tip_length=.17,tip_resolution=50,shaft_resolution=50),color='#C2571A',ambient=.3,smooth_shading=True)
    p.camera_position=[(3,-9,3.8),(0,0,0),(0,0,1)]; p.camera.parallel_projection=True; p.camera.parallel_scale=ps
    p.screenshot('figures/img/t.png',transparent_background=True); im=Image.open('figures/img/t.png'); bg=Image.new('RGB',im.size,'white'); bg.paste(im,mask=im.split()[3]); bg.save('figures/img/m_%s.png'%name)
import sys
d=np.load('data/mol_NH3.npz'); U=d['U']; fq=d['fq']; i=[k for k in range(len(fq)-1) if abs(fq[k]-fq[k+1])<1][0]
H='#E9ECEF'
if len(sys.argv)<2: go('NH3',d['R']*.529177,U[:,6+i].reshape(4,3),U[:,7+i].reshape(4,3),[.31]+[.15]*3,['#3D6FB5']+[H]*3)
c=np.load('data/mode_CH4.npz')
if len(sys.argv)<2: go('CH4',c['R'],c['e1'],c['e2'],[.31]+[.15]*4,['#4A4F57']+[H]*4,rot=.35)
if len(sys.argv)<2 or sys.argv[1]=='PF3':
    c=np.load('data/mode_PF3.npz'); go('PF3',c['R'],c['e1'],c['e2'],[.36]+[.22]*3,['#D98A2B']+['#7FB069']*3,rot=.0,scale=.45,ps=2.3)
