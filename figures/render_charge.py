import numpy as np, pyvista as pv, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
pv.OFF_SCREEN=True
BL='#1F5FA8'; OR='#E07A1F'; 
cm=LinearSegmentedColormap.from_list('d',['#0B2F66','#1F5FA8','#7FB0DE','#F4F4F2','#F5B27A','#E07A1F','#8F3D05'],N=512)
d=np.load('data/exact.npz'); r1,q1=d['r'],d['q']
Rm=2.35
def plot(): 
    p=pv.Plotter(window_size=(2000,2000),lighting='none'); p.set_background('white')
    for pos,i in (((6,-9,9),.75),((-8,-6,3),.35),((0,9,-4),.22)): p.add_light(pv.Light(position=pos,intensity=i,light_type='scene light'))
    p.enable_anti_aliasing('ssaa'); return p
def cam(p,z=1.13):
    p.camera_position=[(3.2,-9.5,3.6),(0,0,0),(0,0,1)]; p.camera.parallel_projection=True; p.camera.parallel_scale=Rm*z
def arrow(p,pt,dr,c,s=.17):
    p.add_mesh(pv.Cone(center=pt,direction=dr,height=s*1.7,radius=s*.62,resolution=40),color=c,smooth_shading=False,ambient=.25,specular=.3)
def tube(p,P,c,rad=.032):
    if len(P)<2: return
    p.add_mesh(pv.lines_from_points(P).tube(radius=rad,n_sides=20),color=c,smooth_shading=True,ambient=.25,specular=.5,specular_power=25)
def shell(p,R):
    p.add_mesh(pv.Sphere(radius=R,theta_resolution=120,phi_resolution=120),color='#9FB6CC',opacity=.24,smooth_shading=True,ambient=.4,specular=.4)
    t=np.linspace(0,2*np.pi,200); 
    p.add_mesh(pv.lines_from_points(np.c_[R*np.cos(t),R*np.sin(t),0*t]).tube(radius=.009),color='#5B7690')
az=np.arange(8)*np.pi/4+np.pi/8
levels=np.array([.1,.3,.5,.7,.9])
Rs=1.55
# a) Born-Oppenheimer: A=(1+cos)/2, radial lines, flux -1 (inward)
p=plot(); shell(p,Rs)
for c in levels:
    th=np.arccos(2*c-1)
    for f in az:
        n=np.array([np.sin(th)*np.cos(f),np.sin(th)*np.sin(f),np.cos(th)])
        tube(p,np.array([n*Rm,n*.24]),BL); arrow(p,n*Rm*.80,-n,BL)
p.add_mesh(pv.Sphere(radius=.27,theta_resolution=80,phi_resolution=80),color='#111111',specular=.8,smooth_shading=True)
cam(p); p.screenshot('figures/img/a.png',transparent_background=True); p.close()
# b) exact: contours of A = q^2 sin^2/(1+q^2-2q cos)
x=np.linspace(1e-4,Rm,900); z=np.linspace(-Rm,Rm,1801); X,Z=np.meshgrid(x,z); R=np.hypot(X,Z); ct=Z/R
Q=np.interp(R,r1,q1); A=Q**2*(1-ct**2)/(1+Q**2-2*Q*ct)
A=np.where(R<=Rm,A,np.nan)
fig=plt.figure(); cs=plt.contour(X,Z,A,levels=levels)
p=plot(); shell(p,Rs)
for lev,segs in zip(levels,cs.allsegs):
    s=max(segs,key=len)
    s=s[::3] if len(s)>60 else s
    rad=np.hypot(*s.T)
    if abs(np.arctan2(s[0,0],s[0,1]))<abs(np.arctan2(s[-1,0],s[-1,1])): s=s[::-1]; rad=rad[::-1]  # start far from axis = incoming
    k=rad.argmin()
    print('level',lev,'turning radius %.3f'%rad.min(),'exit angle deg %.1f'%np.degrees(np.arctan2(s[-1,0],s[-1,1])))
    for f in az:
        P=np.c_[s[:,0]*np.cos(f),s[:,0]*np.sin(f),s[:,1]]
        tube(p,P[:k+1],BL); tube(p,P[k:],OR)
        j=np.argmin(abs(rad[:k+1]-Rm*.80)); arrow(p,P[j],P[min(j+3,len(P)-1)]-P[max(j-3,0)],BL)
# exit arrow for the tube
arrow(p,(0,0,Rm+.12),(0,0,1),OR,.34)
cam(p); p.screenshot('figures/img/b.png',transparent_background=True); p.close()
# c) four spheres
S=np.load('data/sphere.npz'); th,ph,D=S['th'],S['ph'],S['D']; vm=1.15
print('max|D|',abs(D).max((0,1)))
T,F=np.meshgrid(th,ph,indexing='ij')
for i in range(4):
    p=plot(); g=pv.StructuredGrid(np.sin(T)*np.cos(F),np.sin(T)*np.sin(F),np.cos(T)); 
    g['v']=D[:,:,i].ravel(order='F'); m=g.extract_surface(algorithm='dataset_surface').compute_normals(auto_orient_normals=True,consistent_normals=True)
    p.add_mesh(m,scalars='v',cmap=cm,clim=(-vm,vm),smooth_shading=True,show_scalar_bar=False,ambient=.66,diffuse=.40,specular=.10,specular_power=20,interpolate_before_map=True)
    p.camera_position=[(3.2,-9.5,3.6),(0,0,0),(0,0,1)]; p.camera.parallel_projection=True; p.camera.parallel_scale=1.03
    p.screenshot(f'figures/img/c{i}.png',transparent_background=True); p.close()
