"""Missing electronic response (Eq. 27) in real molecules with the published basis-free Gamma
(Gamma', Gamma'' of Bian et al. arXiv:2407.19313, Eqs 28,41-46; sigma_A=0.2 r_vdW; no spin part for closed shells). RHF, atomic units."""
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from pyscf import gto, scf, dft, hessian
from pyscf.geomopt import geometric_solver as gs
B=1.8897259886
VDW={'H':1.20,'C':1.70,'N':1.55,'O':1.52}
MOL={'H2O':'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
     'NH3':'N 0 0 0.1; H 0 0.9377 -0.2816; H 0.8121 -0.4689 -0.2816; H -0.8121 -0.4689 -0.2816',
     'H2CO':'C 0 0 -0.5265; O 0 0 0.6555; H 0 0.9325 -1.1133; H 0 -0.9325 -1.1133'}
def dbasis(sym,base):
    """uncontracted basis plus the functions needed to represent d/dR: p for every s exponent, d for every p exponent"""
    out={}
    for a in set(sym):
        b=gto.basis.load(base,a); ex={}
        for sh in b:
            for r in sh[1:]: ex.setdefault(sh[0],set()).add(round(r[0],10))
        for l in (0,1):
            for x in sorted(ex.get(l,())):
                t=ex.setdefault(l+1,set())
                if l==1 and x not in {round(r[0],10) for sh in b if sh[0]==1 for r in sh[1:]}: continue
                if all(abs(np.log(x/y))>.25 for y in t): t.add(x)
        out[a]=[[l,[x,1.]] for l in sorted(ex) for x in sorted(ex[l],reverse=True)]
    return out
def mk(sym,R,basis): 
    if isinstance(basis,str) and basis.startswith('d:'): basis=dbasis(sym,basis[2:])
    return gto.M(atom=[[s,tuple(x)] for s,x in zip(sym,R)],unit='Bohr',basis=basis,verbose=0,symmetry=False)
def rhf(m,dm=None):
    mf=scf.RHF(m); mf.conv_tol=1e-12; mf.conv_tol_grad=1e-8; mf.kernel(dm); assert mf.converged; return mf
def gamma_ao(m,sig_fac=.2,level=5):
    """real matrices g_i=<mu|Gamma_i|nu>  (hbar=1; Gamma=(1/2i)(theta p+p theta)= -(1/2)(theta grad + grad theta))"""
    R=m.atom_coords(); n=m.natm; M=m.atom_mass_list(); sg=np.array([sig_fac*VDW[m.atom_symbol(a)]*B for a in range(n)])
    gr=dft.gen_grid.Grids(m); gr.level=level; gr.prune=None; gr.build(); X=gr.coords; W=gr.weights
    ao=dft.numint.eval_ao(m,X,deriv=1); d2=((X[:,None]-R[None])**2).sum(2)
    lw=np.log(M)-d2/sg**2; lw-=lw.max(1,keepdims=True); th=np.exp(lw); th/=th.sum(1,keepdims=True)
    def sym(f,c):  # <mu| -(1/2)(f d_c + d_c f) |nu> = -(1/2)[<mu|f d_c nu> - <d_c mu|f nu>]
        a=ao[0].T@((W*f)[:,None]*ao[1+c]); return -.5*(a-a.T)
    P=np.array([[sym(th[:,a],c) for c in range(3)] for a in range(n)])
    J=[]
    eps=[(1,2,0),(2,0,1),(0,1,2)]
    for b in range(n):
        r=X-R[b]; J.append([sym(r[:,i]*th[:,b],j)-sym(r[:,j]*th[:,b],i) for i,j,_ in eps])
    J=np.array(J); G=P.copy()
    for b in range(n):
        z=np.exp(-((R-R[b])**2).sum(1)/(2*(sg+sg[b])**2)); R0=z@R/z.sum(); q=R-R0
        K=(z[:,None,None]*(q[:,:,None]*q[:,None,:])).sum(0)-(z*(q*q).sum(1)).sum()*np.eye(3)
        w=np.einsum('ij,jmn->imn',np.linalg.inv(K),J[b])
        for a in range(n):
            for k,(i,j,_) in enumerate(eps): G[a,k]+=z[a]*(q[a,i]*w[j]-q[a,j]*w[i])
    return G
def run(name,basis,sig_fac=.2,G=None):
    sym=[x.split()[0] for x in MOL[name].split(';')]; R=np.array([[float(t) for t in x.split()[1:]] for x in MOL[name].split(';')])*B
    m0=mk(sym,R,'cc-pvtz'); m0=gs.optimize(scf.RHF(m0),verbose=0); R=m0.atom_coords()
    from pyscf.hessian import thermo
    mfh=rhf(m0); hs=mfh.Hessian().kernel(); fr=thermo.harmonic_analysis(m0,hs)
    m=mk(sym,R,basis); mf=rhf(m); C=mf.mo_coeff; no=m.nelectron//2; Co,Cv=C[:,:no],C[:,no:]; e=mf.mo_energy; D=e[no:,None]-e[None,:no]; S=m.intor('int1e_ovlp')
    if G is None: G=gamma_ao(m,sig_fac)
    d=m.intor('int1e_ipovlp',comp=3); d=-d  # <mu|grad nu> = -<grad mu|nu>
    rr=m.intor('int1e_r',comp=3)
    def resp(g):
        w=g/D
        for it in range(200):
            A=Cv@w@Co.T; A=A-A.T; k=mf.get_k(m,A,hermi=2); wn=(g+Cv.T@k@Co)/D
            if abs(wn-w).max()<1e-11: break
            w=wn
        A=Cv@w@Co.T; A=A-A.T
        return w,2*np.array([np.sum(A.T*d[c]) for c in range(3)])
    def analyse(v,h=1e-3):
        v=v/np.linalg.norm(v); Rs=[]; out=[]
        for s in (1,-1):
            mp=mk(sym,R+s*h*v,basis); mfp=rhf(mp,mf.make_rdm1()); Cp=mfp.mo_coeff[:,:no]
            X=gto.intor_cross('int1e_ovlp',m,mp); O=Co.T@X@Cp; u,_,vt=np.linalg.svd(O); Cp=Cp@(vt.T@u.T)
            dm=mfp.make_rdm1(); out.append((Cv.T@X@Cp,np.array([np.sum(dm*mp.intor('int1e_r',comp=3)[c]) for c in range(3)])))
        gd=(out[0][0]-out[1][0])/(2*h); pdip=(out[0][1]-out[1][1])/(2*h)
        gg=Cv.T@np.einsum('ac,acmn->mn',v,G)@Co
        w1,p1=resp(gd); w2,p2=resp(gg)
        ew=lambda a,b:4*np.sum(a*b)  # response energy metric
        lag=np.linalg.norm(gd-gg)/np.linalg.norm(gd); miss=np.sqrt(np.sum((w1-w2)**2*D)/np.sum(w1**2*D))
        return lag,miss,pdip,p1,p2
    res=[]
    T=np.zeros((m.natm,3)); T[:,1]=1; axis=np.array([.3,.5,.8]); cm=(m.atom_mass_list()@R)/m.atom_mass_list().sum()
    L=[('translation',T),('rotation',np.cross(axis,R-cm))]+[('%.0f cm-1'%f.real,mo) for f,mo in zip(fr['freq_wavenumber'],fr['norm_mode'])]
    print(name,basis,'nao',m.nao,'E %.6f'%mf.e_tot,'sigma factor',sig_fac,flush=True)
    for lab,v in L:
        lag,miss,pd,p1,p2=analyse(np.array(v))
        print('  %-12s lag %.4f  missing response %.4f | p_e dipole %s ref %s Gamma %s'%(lab,lag,miss,np.round(pd,4),np.round(p1,4),np.round(p2,4)),flush=True); res.append((lab,lag,miss,pd,p1,p2))
    return res
if __name__=='__main__': run(sys.argv[1],sys.argv[2],float(sys.argv[3]) if len(sys.argv)>3 else .2)
