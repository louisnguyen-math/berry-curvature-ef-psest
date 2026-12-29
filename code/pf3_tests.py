"""PF3 tests of Table VI: mixing of nu4 with nu3, and density functionals."""
from london_g import *
import sys
F.calib(); sym,R,M,fr,L=modes('PF3',None,'HF'); n=4; sm=np.sqrt(np.repeat(M,3)); Z=np.array([15,9,9,9.]); ps=pairs(fr,L,n)
def els(sy,R,b,xc,ps,sm,h=1e-2):
    """2x2 (nu4,nu3) curvature matrices for the circular components: returns el and nuc 'g*zeta' forms and zeta forms"""
    D=ref(F.gen(sy,R,b,0),xc).make_rdm1(); a=[ps[0][1],ps[1][1]]; c=[ps[0][2],ps[1][2]]
    # orient pair 1 to pair 0 : fix common C3 phase by making the cross zeta form diagonal-consistent
    f=lambda x:(x/sm).reshape(n,3); z=lambda x,y:np.cross(x.reshape(n,3),y.reshape(n,3)).sum(0)[2]
    # rotate pair 1 in its plane so that coupling Z01 = z(a0,c1) maximal & z(a0,a1)=0
    a1,c1=a[1],c[1]
    best=min(np.linspace(0,2*np.pi,3601),key=lambda t:-z(a[0],-np.sin(t)*a1+np.cos(t)*c1)); a[1],c[1]=np.cos(best)*a1+np.sin(best)*c1,-np.sin(best)*a1+np.cos(best)*c1
    ze=np.array([[z(a[i],c[j]) for j in (0,1)] for i in (0,1)])
    out=np.zeros((2,2)); nu=np.zeros((2,2))
    for i in (0,1):
        for j in (0,1):
            x,y=f(a[i]),f(c[j]); nx,ny=np.linalg.norm(x),np.linalg.norm(y); out[i,j]=curl(sy,R,b,xc,x/nx,y/ny,h,D)*nx*ny*MM.MP; nu[i,j]=np.sum(Z*(x[:,0]*y[:,1]-x[:,1]*y[:,0]))*MM.MP
    return ze,nu,out
ze,nu,el=els(sym,R,'cc-pvtz','HF',ps,sm); print('zeta',ze.round(4).tolist(),'nuc',nu.round(4).tolist(),'el',el.round(4).tolist(),flush=True)
for th in np.radians([-20,-10,-5,-2,0,2,5,10,20]):
    v=np.array([np.cos(th),np.sin(th)]); print('mix %.0f deg zeta %.4f g %.4f'%(np.degrees(th),v@ze@v,(v@(nu+el)@v)/(v@ze@v)),flush=True)
f0,a,c,zt=ps[0]
for xc in ('lda,vwn','pbe','blyp','b3lyp','pbe0','bhandhlyp'):
    try:
        d=[(a/sm).reshape(n,3),(c/sm).reshape(n,3)]; sc=[np.linalg.norm(x) for x in d]
        e=curl(sym,R,'cc-pvdz',xc,d[0]/sc[0],d[1]/sc[1],1e-2,ref(F.gen(sym,R,'cc-pvdz',0),xc).make_rdm1())*sc[0]*sc[1]*MM.MP/zt; print('XC',xc,'el %.4f g %.4f'%(e,.4754+e),flush=True)
    except Exception as x: print('XC',xc,'failed',repr(x)[:90],flush=True)
