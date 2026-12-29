"""Independent implementation written directly from Eqs. 47,51,122,130-133,136 of arXiv:2411.13866 as operator symbols:
Gamma(v) = sum_I v_I.Gamma_I acting on a plane-wave-like test function, compared with vibrational_g.fields."""
import sys
import numpy as np, vibrational_g as M
rng=np.random.default_rng(1); n=4; R=rng.normal(size=(n,3))*1.5; m=np.array([14.,1,1,12]); sg=np.array([.7,.5,.6,.8]); G=np.array([.4,-.3,.2]); v=rng.normal(size=(n,3)); b=.37; Bv=np.array([0,0,b])
psi=lambda x: np.exp(-.3*((x-.2)**2).sum())*(1+x[0]*x[1]+1j*x[2]-.4*x[1])
def grad(f,x,h=1e-4): return np.array([(f(x+h*e)-f(x-h*e))/(2*h) for e in np.eye(3)])
def th(I,x): w=np.array([m[J]*np.exp(-((x-R[J])**2).sum()/sg[J]**2) for J in range(n)]); return w[I]/w.sum()     # 47
pi=lambda f: (lambda x: -1j*grad(f,x)+.5*np.cross(Bv,x-G)*f(x))                 # p+eA, e=hbar=1, A=B x (r-G)/2
def k(J,f): return lambda x: pi(f)(x)-np.cross(Bv,x-R[J])*f(x)                    # 18
def sym(J,x): return th(J,x)*k(J,psi)(x)+k(J,lambda y: th(J,y)*psi(y))(x)          # Theta k + k Theta
z=np.array([[np.exp(-((R[I]-R[J])**2).sum()/(2*(sg[I]+sg[J])**2)) for J in range(n)] for I in range(n)]) # 131
def gam(x):
    out=np.zeros((n,3),complex)
    for I in range(n): out[I]+=sym(I,x)/2j                                          # 121
    for J in range(n):
        X0=(z[:,J,None]*R).sum(0)/z[:,J].sum()                                       # 132
        K=sum(z[I,J]*(np.outer(R[I],R[I])-np.outer(X0,X0)-(R[I]@R[I]-X0@X0)*np.eye(3)) for I in range(n)) # 133
        w=np.linalg.solve(K.astype(complex),np.cross(x-R[J],sym(J,x))/2j)
        for I in range(n): out[I]+=z[I,J]*np.cross(R[I]-X0,w)                        # 130
    return out
for _ in range(3):
    x=rng.normal(size=3)
    # 51: -i Gamma - (Q-Theta)/2 B x (X-G): move the Theta part into Gamma
    paper=sum(v[I]@(gam(x)[I]+.5j*th(I,x)*np.cross(Bv,R[I]-G)*psi(x)) for I in range(n))
    F=lambda y:M.fields(m,sg,R,y[None],G,[v])[0][0,0]; f=M.fields(m,sg,R,x[None],G,[v])[1][0,0]
    div=sum((F(x+1e-4*e)[i]-F(x-1e-4*e)[i])/2e-4 for i,e in enumerate(np.eye(3)))
    code=-(F(x)@grad(psi,x)+.5*div*psi(x))+1j*b*f*psi(x)
    print('paper',np.round(paper,8),' code',np.round(code,8),' diff %.1e'%abs(paper-code))
