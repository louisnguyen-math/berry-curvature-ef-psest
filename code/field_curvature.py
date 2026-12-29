"""Missing curvature Omega per unit magnetic field for molecules (RHF, atomic units), with the published field-dependent
Gamma of Bhati et al. arXiv:2411.13866 (Eqs 17-19,47,121-136), sigma_A=0.2 r_vdW. The q_eff term is included as
Gt_I = Gamma_I + (i/2) Theta_I B x (X_I-G), which has the same expectation value at first order in B."""
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from pyscf import gto, scf, dft
from pyscf.hessian import thermo
from pyscf.geomopt import geometric_solver as gs
import missing_response as Q
from missing_response import B as BOHR, VDW, mk
Q.MOL['H3+']='H 0 0.505 0; H 0.4373 -0.2525 0; H -0.4373 -0.2525 0'
Q.MOL['CH4']='C 0 0 0; H 0.6276 0.6276 0.6276; H 0.6276 -0.6276 -0.6276; H -0.6276 0.6276 -0.6276; H -0.6276 -0.6276 0.6276'
VDW.update({'Li':1.82,'F':1.47})
CH={'H3+':1}
eps=np.zeros((3,3,3))
for i,j,k in ((0,1,2),(1,2,0),(2,0,1)): eps[i,j,k]=1; eps[j,i,k]=-1
ME=1822.888486
def gen(sym,R,basis,ch):
    if isinstance(basis,str) and basis.startswith('d:'): basis=Q.dbasis(sym,basis[2:])
    return gto.M(atom=[[s,tuple(x)] for s,x in zip(sym,R)],unit='Bohr',basis=basis,verbose=0,symmetry=False,charge=ch)
def rhfB(m,Bv,G,dm=None):
    with m.with_common_origin(G): L=m.intor('int1e_cg_irxp',comp=3)      # <mu|r x nabla|nu>, checked below
    h=m.intor('int1e_kin')+m.intor('int1e_nuc')-.5j*np.einsum('c,cmn->mn',Bv,L*SG)
    mf=scf.RHF(m); mf.get_hcore=lambda *a:h; mf.conv_tol=1e-13; mf.conv_tol_grad=1e-9; mf.max_cycle=100
    mf.kernel(dm if dm is not None else scf.RHF(m).get_init_guess().astype(complex)); assert mf.converged,'scf'; return mf
def gamma_fields(m,G,level,sf=.2,blk=15000):
    gr=dft.gen_grid.Grids(m); gr.level=level; gr.prune=None; gr.build(); A=B_=0
    for p in range(0,len(gr.weights),blk):
        a,b=_gamma_block(m,G,gr.coords[p:p+blk],gr.weights[p:p+blk],sf); A=A+a; B_=B_+b
    return A,B_
def _gamma_block(m,G,X,W,sf):
    """returns Gamma0 (n,3,ao,ao) real, Gamma1 (3,n,3,ao,ao): Gt = Gamma0 + sum_c B_c * i * Gamma1_c"""
    R=m.atom_coords(); n=m.natm; M=m.atom_mass_list(); sg=np.array([sf*VDW[m.atom_symbol(a)]*BOHR for a in range(n)])
    ao=dft.numint.eval_ao(m,X,deriv=1); d2=((X[:,None]-R[None])**2).sum(2)
    lw=np.log(M)-d2/sg**2; lw-=lw.max(1,keepdims=True); th=np.exp(lw); th/=th.sum(1,keepdims=True)
    def sym(f,c): a=ao[0].T@((W*f)[:,None]*ao[1+c]); return -.5*(a-a.T)
    def mul(f): return ao[0].T@((W*f)[:,None]*ao[0])
    P=np.array([[sym(th[:,a],c) for c in range(3)] for a in range(n)]); G0=P.copy()
    nao=m.nao; G1=np.zeros((3,n,3,nao,nao))
    cr=lambda c,V: np.einsum('jk,...k->...j',eps[:,c,:],V)  # (e_c x V)_j = eps_jck V_k
    for c in range(3):
        for a in range(n):
            f=-.5*cr(c,R[a]-X)*th[:,[a]]
            for j in range(3): G1[c,a,j]=mul(f[:,j])
    e3=[(1,2),(2,0),(0,1)]
    for b in range(n):
        r=X-R[b]; J0=np.array([sym(r[:,i]*th[:,b],j)-sym(r[:,j]*th[:,b],i) for i,j in e3])
        z=np.exp(-((R-R[b])**2).sum(1)/(2*(sg+sg[b])**2)); R0=z@R/z.sum(); q=R-R0
        K=(z[:,None,None]*(q[:,:,None]*q[:,None,:])).sum(0)-(z*(q*q).sum(1)).sum()*np.eye(3); Ki=np.linalg.inv(K)
        def add(J,Gt):
            w=np.einsum('ij,jmn->imn',Ki,J)
            for a in range(n):
                for k,(i,j) in enumerate(e3): Gt[a,k]+=z[a]*(q[a,i]*w[j]-q[a,j]*w[i])
        add(J0,G0)
        for c in range(3):
            ex=.5*cr(c,X-G)-cr(c,r)          # k_J - p for unit field
            t=-np.cross(r,ex)*th[:,[b]]      # (1/i) -> -i
            add(np.array([mul(t[:,k]) for k in range(3)]),G1[c])
    return G0,G1
SG=1.
def calib():
    global SG
    m=gto.M(atom='H 0 0 0',basis=[[1,[1.,1.]]],spin=1,verbose=0)
    with m.with_common_origin((0,0,0)): L=m.intor('int1e_cg_irxp',comp=3)[2]
    S=m.intor('int1e_ovlp'); lx=L[1,0]/S[0,0]  # (x d_y - y d_x) p_x = p_x -> x*0 - y*1 ... => -p_y
    SG=-1./lx; assert abs(abs(lx)-1)<1e-10
def run(name,basis,b=2e-3,h=5e-3,level=4,sf=.2,axes=(0,1,2),others=(),tag=''):
    calib(); at=Q.MOL[name].split(';'); sym=[x.split()[0] for x in at]; ch=CH.get(name,0)
    R=np.array([[float(t) for t in x.split()[1:]] for x in at])*BOHR
    m0=gen(sym,R,'cc-pvtz',ch); m0=gs.optimize(scf.RHF(m0),verbose=0); R=m0.atom_coords(); mfh=scf.RHF(m0).run(conv_tol=1e-12)
    fr=thermo.harmonic_analysis(m0,mfh.Hessian().kernel()); M=m0.atom_mass_list(isotope_avg=False)*ME; n=len(sym)
    cm=(M@R)/M.sum(); R=R-cm; O=np.zeros(3)
    m=gen(sym,R,basis,ch); no=m.nelectron//2; N=3*n
    Bcurv=np.zeros((3,N,N)); dA=np.zeros((3,N,N)); lag=np.zeros((3,N,N))
    geo=[(i,s) for i in range(N) for s in (1,-1)]; mols={}
    G0,G1=gamma_fields(m,O,level,sf); base={c:rhfB(m,b*np.eye(3)[c],O) for c in axes}; X_dA={q:np.zeros((3,N,2,N)) for q in others}
    G0=G0.reshape(N,m.nao,m.nao); G1=G1.reshape(3,N,m.nao,m.nao)
    g=np.zeros((3,N,m.nao-no,no),complex); at_=np.zeros((3,N,2,N))
    for i,s in geo:
        Rp=R.copy(); Rp[i//3,i%3]+=s*h; mp=gen(sym,Rp,basis,ch); X=gto.intor_cross('int1e_ovlp',m,mp)
        g0,g1=gamma_fields(mp,O,level,sf); g0=g0.reshape(N,m.nao,m.nao); g1=g1.reshape(3,N,m.nao,m.nao)
        go={q:tuple(z.reshape(-1,m.nao,m.nao) for z in gamma_fields(mp,O,level,q)) for q in others}
        for c in axes:
            mf=base[c]; Co=mf.mo_coeff[:,:no]; Cv=mf.mo_coeff[:,no:]; mfp=rhfB(mp,b*np.eye(3)[c],O,mf.make_rdm1()); Cp=mfp.mo_coeff[:,:no]
            u,_,vt=np.linalg.svd(Co.conj().T@X@Cp); Cp2=Cp@(vt.conj().T@u.conj().T)
            g[c,i]+=s*(Cv.conj().T@X@Cp2)/(2*h)
            D=mfp.make_rdm1()      # a_i = <-i Gt_i> = -i Tr[D (G0 + i b G1)]
            at_[c,i,0 if s>0 else 1]=np.array([(-1j*np.sum(D.T*(g0[k]+1j*b*g1[c,k]))).real for k in range(N)])
            for q in others: X_dA[q][c,i,0 if s>0 else 1]=np.array([(-1j*np.sum(D.T*(go[q][0][k]+1j*b*go[q][1][c*N+k]))).real for k in range(N)])
        print('.',end='',flush=True)
    for c in axes:
        mf=base[c]; Co=mf.mo_coeff[:,:no]; Cv=mf.mo_coeff[:,no:]
        Bcurv[c]=4*np.einsum('iao,jao->ij',g[c].conj(),g[c]).imag/b
        da=(at_[c,:,0]-at_[c,:,1])/(2*h); dA[c]=(da-da.T)/b
        gl=g[c]-np.array([Cv.conj().T@(G0[k]+1j*b*G1[c,k])@Co for k in range(N)]); lag[c]=4*np.einsum('iao,jao->ij',gl.conj(),gl).imag/b
    # bare nuclear part: -Q_I delta_IJ eps_ijc
    bare=np.zeros((3,N,N)); Z=m.atom_charges()
    for c in range(3):
        for a in range(n): bare[c][3*a:3*a+3,3*a:3*a+3]=-Z[a]*eps[:,:,c]
    ne=m.nelectron; T=np.tile(np.eye(3),(n,1))
    print('\n####',name,basis,'nao',m.nao,'E %.6f'%base[axes[0]].e_tot)
    print('sum rule: sum_IJ B_(Ix,Jy)/N_e for B along z (should be 1): %.5f'%((T.T@Bcurv[2]@T)[0,1]/ne),' Gamma part: %.5f'%((T.T@dA[2]@T)[0,1]/ne))
    # mass-weighted basis: 3 translations, 3 rotations, vibrations
    sm=np.sqrt(np.repeat(M,3)); V=[]; lab=[]
    for k in range(3): V.append(sm*T[:,k]); lab.append('T')
    for k in range(3): V.append(sm*np.cross(np.eye(3)[k],R).ravel()); lab.append('R')
    fq=[]
    for w,mo in zip(fr['freq_wavenumber'],fr['norm_mode']): V.append(sm*mo.ravel()); lab.append('V'); fq.append(w.real)
    q,_=np.linalg.qr(np.array(V).T); U=q/sm[:,None]; lab=np.array(lab)
    Om=Bcurv-dA; tr=lambda A:np.einsum('ip,cij,jq->cpq',U,A,U)*ME  # units: per proton-scale mass
    BB,DD,OO,LL,NN=map(tr,(Bcurv,dA,Om,lag,bare)); f=lambda A,a,b_:np.sqrt((A[:,lab==a][:,:,lab==b_]**2).sum())
    print('block   |Berry|   |Gamma part|  |Omega|   |lag|   |Omega|/|Berry|  |total=bare+Berry|')
    for a,b_ in (('T','T'),('T','R'),('T','V'),('R','R'),('R','V'),('V','V')):
        print('  %s%s  %9.4f %9.4f %9.4f %9.4f   %.3f   %9.4f'%(a,b_,f(BB,a,b_),f(DD,a,b_),f(OO,a,b_),f(LL,a,b_),f(OO,a,b_)/max(f(BB,a,b_),1e-12),f(BB+NN,a,b_)),flush=True)
    vi=np.where(lab=='V')[0]
    for x in range(len(fq)-1):
        if abs(fq[x]-fq[x+1])<.5:
            u=NN[:,vi[x],vi[x+1]]; u=u/np.linalg.norm(u); kk=0; z=lambda A:(u@A[:,vi[x],vi[x+1]])*1836.15267/ME
            print('  pair %.0f cm-1 (%d): g_v bare %.4f  Berry %.4f  exact %.4f | Gamma part %.4f  PS theory %.4f  missing %.4f (lag %.4f)'%(fq[x],kk,z(NN),z(BB),z(NN+BB),z(DD),z(NN+DD),z(OO),z(LL)),flush=True)
    ex={}
    for q in others:
        t=(X_dA[q][:,:,0]-X_dA[q][:,:,1])/(2*h); ex['dA_%g'%q]=(t-t.transpose(0,2,1))/b
    np.savez('data/mol_%s%s.npz'%(name.replace('+','p'),tag),B=Bcurv,dA=dA,lag=lag,bare=bare,U=U,fq=fq,R=R,M=M,**ex)
if __name__=='__main__': run(sys.argv[1],sys.argv[2],axes=(2,),others=(),tag=sys.argv[3],h=float(sys.argv[4]) if len(sys.argv)>4 else 5e-3) if len(sys.argv)>3 else run(sys.argv[1],sys.argv[2])
