"""Curvature identity on a stretched cone k(x sx + s y sy)+m sz, Gamma_theta=-(i/2)sz, lower level, hbar=k=1."""
import numpy as np
s,m=.5,-.6
n,nf=161,241; r=np.linspace(.06,2,n); th=np.linspace(0,2*np.pi,nf); r_,t_=np.meshgrid(r,th,indexing='ij'); X,Y=r_*np.cos(t_),r_*np.sin(t_)
sx=np.array([[0,1],[1,0]],complex);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1.,-1]).astype(complex)
lam=np.sqrt(X**2+s*s*Y**2+m*m)
B=np.zeros_like(X);LG=B.copy()
for i in range(n):
    for j in range(nf):
        a,b=X[i,j],Y[i,j]; w,v=np.linalg.eigh(a*sx+s*b*sy+m*sz); p,q=v[:,0],v[:,1]; r2=a*a+b*b
        dx=-np.vdot(q,sx@p)/(w[1]-w[0]); dy=-np.vdot(q,s*sy@p)/(w[1]-w[0]); g=np.vdot(q,-.5j*sz@p)
        lx,ly=dx-g*(-b/r2),dy-g*(a/r2)
        B[i,j]=2*(np.conj(dx)*dy).imag; LG[i,j]=2*(np.conj(lx)*ly).imag
# a = <-i Gamma> = -(1/2)<sz> dtheta, <sz>=-m/lam ; da = (1/r) d/dr(a_theta)
f=lambda a,b: .5*m/np.sqrt(a*a+s*s*b*b+m*m)
e=1e-5; r2=X**2+Y**2
da=(X*(f(X+e,Y)-f(X-e,Y))+Y*(f(X,Y+e)-f(X,Y-e)))/(2*e)/r2
print("identity max error",abs(B-da-LG).max()); 
i0=np.argmin(abs(r-1)); j0=0; l=lam[i0,j0]
print("eq check",B[i0,j0],-m*s/(2*l**3),da[i0,j0],-m/(2*l**3),LG[i0,j0],m*(1-s)/(2*l**3)); print(B.min(),da.min(),LG.min(),LG.max())
np.savez('data/cone.npz',X=X,Y=Y,r=r,th=th,lam=lam,B=B,da=da,lag=LG)
