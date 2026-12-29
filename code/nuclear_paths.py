"""Test of the missing force on a gapped conical intersection (s=1: round).
H_el = k(x sx + s y sy) + m sz + K(x^2+s^2 y^2)/2 ;  Gamma = -(i/2) sz c(r) dtheta, c=r^2/(r^2+c0^2).
A: mixed quantum-classical (Ehrenfest) motion, B: phase-space electronic structure theory, C: B + missing force."""
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
sx=np.array([[0,1],[1,0]],complex);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1.,-1]).astype(complex);I=np.eye(2)
k,s,m,K,c0,M=1.,1.,1.,1.5,.6,40.
Hel=lambda R:k*(R[0]*sx+s*R[1]*sy)+m*sz+.5*K*(R[0]**2+s*s*R[1]**2)*I
dHel=lambda R:(k*sx+K*R[0]*I,k*s*sy+K*s*s*R[1]*I)
def Gam(R):
    d=R@R+c0**2; return (-.5j*sz*(-R[1]/d),-.5j*sz*(R[0]/d))
def low(H): w,v=np.linalg.eigh(H); return w[0],v[:,0],w[1],v[:,1]
def Om(R,hb,e=1e-5):
    """Omega_xy = lag + curl, from its definition"""
    _,p0,_,p1=low(Hel(R)); E0,_,E1,_=low(Hel(R)); dH=dHel(R); G=Gam(R)
    lag=[(-np.vdot(p1,dH[i]@p0)/(E1-E0)-np.vdot(p1,G[i]@p0)) for i in (0,1)]
    ex,ey=np.array([e,0]),np.array([0,e])
    F=(Gam(R+ex)[1]-Gam(R-ex)[1]-Gam(R+ey)[0]+Gam(R-ey)[0])/(2*e)
    L=2*hb*(np.conj(lag[0])*lag[1]).imag; C=(1j*hb*np.vdot(p0,F@p0)).real
    return L+C
def HPS(R,P,hb):
    G=Gam(R); A=[P[i]*I-1j*hb*G[i] for i in (0,1)]; return sum(a@a for a in A)/(2*M)+Hel(R)
def dE(R,P,hb,e=1e-5):
    E=lambda R,P:np.linalg.eigvalsh(HPS(R,P,hb))[0]; d=np.eye(2)*e
    return np.array([(E(R+x,P)-E(R-x,P))/(2*e) for x in d]),np.array([(E(R,P+x)-E(R,P-x))/(2*e) for x in d])
def run(hb,R0,v0,T,n=1500):
    t=np.linspace(0,T,n); o=dict(t_eval=t,rtol=1e-9,atol=1e-10)
    E0,p0,E1,p1=low(Hel(R0)); dH=dHel(R0)
    dp=sum(v0[i]*(-np.vdot(p1,dH[i]@p0)/(E1-E0)) for i in (0,1)); psi=p0+1j*hb*dp/(E1-E0)*p1; psi/=np.linalg.norm(psi)
    def fA(t,y):
        R=y[:2].real; ps=y[4:]; ps=ps/np.linalg.norm(ps); d=dHel(R)
        return np.r_[y[2:4],[-np.vdot(ps,d[i]@ps).real/M for i in (0,1)],-1j/hb*(Hel(R)@y[4:])]
    A=solve_ivp(fA,(0,T),np.r_[R0,v0,psi].astype(complex),method='DOP853',**o)
    P0=fsolve(lambda P:(dE(R0,P,hb,1e-3)[1]-v0)*M,M*v0)
    def fB(t,y,add):
        gR,gP=dE(y[:2],y[2:],hb); f=-gR
        if add: O=Om(y[:2],hb); f=f+np.array([-O*gP[1],O*gP[0]])
        return np.r_[gP,f]
    B=solve_ivp(fB,(0,T),np.r_[R0,P0],args=(False,),**o); C=solve_ivp(fB,(0,T),np.r_[R0,P0],args=(True,),**o)
    pe=np.array([abs(np.vdot(low(Hel(R))[3],p))**2/np.vdot(p,p).real for R,p in zip(A.y[:2].T.real,A.y[4:].T)])
    return t,A.y[:2].T.real,B.y[:2].T,C.y[:2].T,pe.max()
if __name__=='__main__':
    R0=np.array([1.4,0.]); v0=np.array([0.,0.]); T=float(sys.argv[1]) if len(sys.argv)>1 else 150.
    def axis(X):
        r=np.linalg.norm(X,axis=1); j=[i for i in range(1,len(r)-1) if r[i]>r[i-1] and r[i]>=r[i+1]]
        u=np.unwrap(2*np.arctan2(X[j,1],X[j,0]))/2; return len(j),np.degrees(u[-1])
    for hb in (1.,.5,.25):
        t,A,B,C,pe=run(hb,R0,v0,T,4000)
        n=lambda X:np.linalg.norm(X-A,axis=1).max()
        print("hbar",hb,"max distance PSEST %.4f, with missing force %.4f, excited %.1e"%(n(B),n(C),pe),"last turning point (count,deg):",[axis(X) for X in (A,B,C)],flush=True)
        if hb==1.: np.savez('data/traj.npz',t=t,A=A,B=B,C=C)
