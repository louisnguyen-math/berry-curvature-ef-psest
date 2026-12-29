"""Data for Figure 2. Units hbar=M=K=1.
(1) exact j=1/2 state of H=-lap/2 + r^2/2 + k R.sigma : Psi=(f-g n.sigma)u
(2) curvature identity on the unit sphere for a smooth Gamma"""
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import eigsh
k=3.0; N=6000; L=9.0; h=L/(N+1); r=h*np.arange(1,N+1)
# F=r f, G=r g
T=lambda l: diags([-.5/h**2*np.ones(N-1),1/h**2+l*(l+1)/(2*r**2)+r**2/2,-.5/h**2*np.ones(N-1)],[-1,0,1])
C=diags(-k*r)
H=bmat([[T(0),C],[C,T(1)]]).tocsc()
E,v=eigsh(H,k=1,sigma=-k*k/2-1)
f=v[:N,0]/r; g=v[N:,0]/r; s=np.sign(f[10]); f*=s; g*=s
q=g/f; m=r<5.5
print("E0",E[0],"BO min",-k*k/2,"f>0",(f[m]>0).all(),"q range",q[m].min(),q[m].max())
for x in (.25,.5,1,2,3): print("q(%.2f)=%.4f"%(x,np.interp(x,r,q)))
np.savez('data/exact.npz',r=r[m],q=q[m])
# ---- identity on sphere
S=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)/2   # L/hbar
Y=lambda n: 0.12*(n[0]**3-3*n[0]*n[1]**2)*1.0+0.10*n[2]*(n[0]**2-n[1]**2)
def gradY(n,e=1e-5):
    return np.array([(Y(n+e*d)-Y(n-e*d))/(2*e) for d in np.eye(3)])
def Gam(R):
    n=R/np.linalg.norm(R); rr=np.linalg.norm(R)
    s=0.5+0.3*n[2]
    W=np.cross(n,gradY(n))/rr                       # tangential one-form, rotated gradient
    nL=np.einsum('a,abc',n,S)
    G=[]
    for i in range(3):
        c=np.cross(np.eye(3)[i],[0,0,0])
        e=np.eye(3)[i]; rot=np.cross(n,e)/rr         # n x dn
        G.append(-1j*(s*np.einsum('a,abc',rot,S)+W[i]*nL))
    return np.array(G)
def P(R):                                            # projector on lower level
    n=R/np.linalg.norm(R); return .5*np.eye(2)-np.einsum('a,abc',n,S)
def terms(n,e=1e-4):
    G=Gam(n); p=P(n)
    dG=np.array([(Gam(n+e*d)-Gam(n-e*d))/(2*e) for d in np.eye(3)])
    dP=np.array([(P(n+e*d)-P(n-e*d))/(2*e) for d in np.eye(3)])
    psi=np.linalg.eigh(p)[1][:,1]
    Q=np.eye(2)-p
    dperp=np.array([Q@dP[i]@psi for i in range(3)])  # (d_i psi)^perp
    lagv=np.array([dperp[i]-Q@G[i]@psi for i in range(3)])
    a=lambda R:np.array([np.trace(P(R)@(-1j*x)).real for x in Gam(R)])
    da=np.array([(a(n+e*d)-a(n-e*d))/(2*e) for d in np.eye(3)])
    out=np.zeros(4)
    for (i,j,l) in ((0,1,2),(1,2,0),(2,0,1)):
        B=2*np.vdot(dperp[i],dperp[j]).imag
        A=da[i,j]-da[j,i]
        lag=2*np.vdot(lagv[i],lagv[j]).imag
        F=dG[i,j]-dG[j,i]-(G[i]@G[j]-G[j]@G[i])
        out+=n[l]*np.array([B,A,lag,(1j*np.vdot(psi,F@psi)).real])
    return out
x,w=np.polynomial.legendre.leggauss(28); ph=np.linspace(0,2*np.pi,56,endpoint=False)
fl=np.zeros(4);err=0
for c,ww in zip(x,w):
    for p in ph:
        t=terms(np.array([np.sqrt(1-c*c)*np.cos(p),np.sqrt(1-c*c)*np.sin(p),c]))
        fl+=ww*2*np.pi/56*t; err=max(err,abs(t[0]-t[1:].sum()))
print("flux/2pi: B,da,lag,curl",fl/(2*np.pi),"pointwise err",err)
th=np.linspace(1e-3,np.pi-1e-3,121); p2=np.linspace(0,2*np.pi,241)
D=np.array([[terms(np.array([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])) for p in p2] for t in th])
print("ranges",D.min((0,1)),D.max((0,1)))
np.savez('data/sphere.npz',th=th,ph=p2,D=D,flux=fl/(2*np.pi))
