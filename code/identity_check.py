"""Direct test of B = da + lag + curl for 15NH3 (nu4 pair): the curl <F_ij> is computed from its definition, not as a remainder."""
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
import field_curvature as F, missing_response as Q, inspect
from pyscf import gto, dft
src=inspect.getsource(F._gamma_block).replace("def _gamma_block(m,G,X,W,sf):","def blockR(m,G,X,W,sf,R):").replace("R=m.atom_coords(); n=m.natm","n=m.natm"); exec(src,F.__dict__)
def gam(m,R,gr,sf,blk=15000):
    A=B=0
    for p in range(0,len(gr.weights),blk):
        a,b_=F.blockR(m,np.zeros(3),gr.coords[p:p+blk],gr.weights[p:p+blk],sf,R); A=A+a; B=B+b_
    return A.reshape(-1,m.nao,m.nao),B.reshape(-1,m.nao,m.nao)
d=np.load('data/mol_NH3.npz'); R=d['R']; U=d['U']; fq=d['fq']; i=[k for k in range(len(fq)-1) if abs(fq[k]-fq[k+1])<1][0]
n=4; e=[U[:,6+i],U[:,7+i]]; e=[x/np.linalg.norm(x) for x in e]; b=2e-3; F.calib()
m=F.gen(['N','H','H','H'],R,sys.argv[1],0); mf=F.rhfB(m,np.array([0,0,b]),np.zeros(3)); D=mf.make_rdm1(); Si=np.linalg.inv(m.intor('int1e_ovlp'))
gr=dft.gen_grid.Grids(m); gr.level=4; gr.prune=None; gr.build()
op=lambda G,v:np.tensordot(v,G[0]+1j*b*G[1][2*3*n:3*3*n],1)
sf=.2; h=5e-3; G0=gam(m,R,gr,sf); g=[op(G0,v) for v in e]
def der(k,j): return (op(gam(m,R+h*e[k].reshape(n,3),gr,sf),e[j])-op(gam(m,R-h*e[k].reshape(n,3),gr,sf),e[j]))/(2*h)
Fm=der(0,1)-der(1,0)-(g[0]@Si@g[1]-g[1]@Si@g[0]); curl=(1j*np.sum(D.T*Fm)).real/b
z=lambda A:e[0]@A[2]@e[1]
print('per unit field: B %.5f | da %.5f lag %.5f curl(direct) %.5f sum %.5f'%(z(d['B']),z(d['dA']),z(d['lag']),curl,z(d['dA'])+z(d['lag'])+curl))
