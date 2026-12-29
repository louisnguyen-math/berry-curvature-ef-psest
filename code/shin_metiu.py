"""Missing response mu in the Shin-Metiu model (Table III). usage: python code/shin_metiu.py [ion mass, 10 or 200]"""
import sys
NN=201;NR=241;MM=float(sys.argv[1]) if len(sys.argv)>1 else 10.
import numpy as np, scipy.linalg as sl
from scipy.special import erf
L=20.;Rf=5.;N=NN;r=np.linspace(-22,22,N);h=r[1]-r[0]
# sinc-DVR kinetic and derivative
i=np.arange(N);d=i[:,None]-i[None];s=(-1.)**d
with np.errstate(all='ignore'): T=np.where(d==0,np.pi**2/3,2*s/d**2)/(2*h*h);D1=np.where(d==0,0,s/d)/h
sc=lambda x,a:np.where(abs(x)<1e-9,2/(a*np.sqrt(np.pi)),erf(abs(x)/a)/np.maximum(abs(x),1e-12))
def V(R,C): return 1/abs(L/2-R)+1/abs(L/2+R)-sc(R-r,Rf)-sc(L/2-r,C)-sc(L/2+r,C)
def el(R,C): return np.linalg.eigh(T+np.diag(V(R,C)))
def Gam(kind,R):   # Gamma=p/(i hbar) = -d/dr
    if kind=='full': return -D1
    if kind=='third': return -D1/3
    e=[-(r-x)**2/16. for x in (R,L/2,-L/2)];m=np.max(e,0);e=[np.exp(x-m) for x in e];t=e[0]/sum(e); return -.5*(t[:,None]*D1+D1*t[None])
Rg=np.linspace(-9,9,NR);dR=Rg[1]-Rg[0];n=len(Rg);k=np.arange(n);q=k[:,None]-k[None]
with np.errstate(all='ignore'): TR=np.where(q==0,np.pi**2/3,2*(-1.)**q/q**2)/(2*dR*dR)
kinds=('full','sig4','third')
print('  C  min gap | mu: Gamma=p/ih  local (sigma=4)  p/3ih   (0=perfect, 1=no better than Born-Oppenheimer); two lowest vibrational states, M=%g'%MM)
for C in (3,4,5,6,8,10):
    E0=[];num={a:[] for a in kinds};den=[];gap=[]
    for R in Rg:
        w,v=el(R,C);p0=v[:,0];dV=(V(R+1e-4,C)-V(R-1e-4,C))/2e-4
        c=-(v[:,1:].T@(dV*p0))/(w[1:]-w[0])      # <k|d_R psi0>
        gp=w[1:]-w[0];E0.append(w[0]);gap.append(gp[0]);den.append((c*c/gp).sum())
        for a in kinds: g=v[:,1:].T@(Gam(a,R)@p0);num[a].append(((c-g)**2/gp).sum())
    w,v=np.linalg.eigh(TR/MM+np.diag(E0));rho=v[:,0]**2+v[:,1]**2
    print('%5.2f %.1e |'%(C,min(gap)),'  '.join('%8.3f'%np.sqrt((rho*np.array(num[a])).sum()/(rho*np.array(den)).sum()) for a in kinds))
