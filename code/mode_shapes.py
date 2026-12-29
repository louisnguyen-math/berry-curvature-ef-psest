"""Normal modes of CH4 and PF3 drawn in Fig. 2."""
import numpy as np, vibrational_g as M
from pyscf import scf
from pyscf.geomopt import geometric_solver as gs
out={}
import sys
for name in (sys.argv[1:] or ['CH4','PF3']):
    at=M.Q.MOL[name].split(';'); sym=[x.split()[0] for x in at]; n=len(sym); R=np.array([[float(t) for t in x.split()[1:]] for x in at])*M.F.BOHR
    m=gs.optimize(scf.RHF(M.F.gen(sym,R,'cc-pvdz',0)),verbose=0); R=m.atom_coords(); W=np.array([M.ISO[s] for s in sym])*M.ME; R=R-(W@R)/W.sum()
    H=scf.RHF(M.F.gen(sym,R,'cc-pvdz',0)).run().Hessian().kernel().transpose(0,2,1,3).reshape(3*n,3*n); sm=np.sqrt(np.repeat(W,3)); H=(H+H.T)/2/np.outer(sm,sm)
    V=[sm*np.tile(e,n) for e in np.eye(3)]+[sm*np.cross(e,R).ravel() for e in np.eye(3)]; q=np.linalg.qr(np.array(V).T)[0]; P=np.eye(3*n)-q@q.T
    w,L=np.linalg.eigh(P@H@P); k=np.argsort(abs(w))[6:]; k=k[np.argsort(w[k])]; w,L=w[k],L[:,k]; f=np.sqrt(w)*219474.63; Ls=L[:,abs(f-f[0])<2]
    Z=np.array([[np.cross(a.reshape(n,3),c.reshape(n,3)).sum(0)[2] for c in Ls.T] for a in Ls.T]); u,_,_=np.linalg.svd(Z); a=Ls@u[:,0]; c=Ls@(Z.T@u[:,0]); c/=np.linalg.norm(c)
    np.savez('data/mode_%s.npz'%name,R=R/M.F.BOHR,e1=(a/sm).reshape(n,3),e2=(c/sm).reshape(n,3)); print(name,f[0],Ls.shape)
