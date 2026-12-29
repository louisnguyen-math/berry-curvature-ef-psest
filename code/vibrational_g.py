"""Vibrational g factors of degenerate modes, RHF, field along z, with the published Gamma of Bhati et al. arXiv:2411.13866.
Gamma is contracted with the displacement BEFORE integration, so one vector field F and one
scalar f suffice: Gamma(v) = -(F.grad + grad.F)/2 + i B f.
Independent pieces: B (left side), da, lag, curl (from its definition). Checks: closure, translational sum rule, origin.
usage: python code/vibrational_g.py molecule basis widths [origin_x] [all|main|low] [15N] [xc=functional]
The basis d:cc-pvdz is cc-pVDZ, uncontracted, with derivative functions added. Widths are in units of the van der Waals radius."""
import numpy as np, sys, warnings, time; warnings.filterwarnings('ignore')
import field_curvature as F, missing_response as Q
from pyscf import scf, gto, dft
from pyscf.geomopt import geometric_solver as gs
from isotopes import ISO, ME, MP
F.VDW.update({'B':1.92,'F':1.47}); ISO.update({'F':18.99840316,'B':11.00930536})
F.VDW.update({'P':1.80}); ISO.update({'P':30.97376200})
Q.MOL['PF3']='P 0 0 0.50; F 1.369 0 -0.29; F -0.6845 1.18558878 -0.29; F -0.6845 -1.18558878 -0.29'
XC=None
def ref(m):
    """Hartree-Fock, or Kohn-Sham if XC is set (no current dependence)"""
    if XC is None: return scf.RHF(m)
    mf=dft.RKS(m); mf.xc=XC; mf.grids.level=5; return mf
def rhfB(m,Bv,G,dm=None):
    with m.with_common_origin(G): L=m.intor('int1e_cg_irxp',comp=3)
    h=m.intor('int1e_kin')+m.intor('int1e_nuc')-.5j*np.einsum('c,cmn->mn',Bv,L*F.SG)
    if dm is None: dm=ref(m).run(conv_tol=1e-10).make_rdm1().astype(complex)
    mf=ref(m); mf.get_hcore=lambda *a:h; mf.conv_tol=1e-10; mf.conv_tol_grad=3e-8; mf.max_cycle=80; mf.diis_space=12; mf.direct_scf_tol=1e-14; mf.max_memory=3000
    mf.kernel(dm); g=np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)); assert g<1e-6,'scf %g'%g; return mf
ISO.update({'D':2.01410178}); MASS=None   # isotopic masses used in the partition of space, if set
BF=2e-3; ez=np.array([0,0,1.])
def hess(sym,R,ch):
    n=len(sym)
    if XC is None: return ref(F.gen(sym,R,'cc-pvtz',ch)).run(conv_tol=1e-12).Hessian().kernel().transpose(0,2,1,3).reshape(3*n,3*n)
    H=np.zeros((3*n,3*n)); d=5e-3; dm=None
    for i in range(3*n):
        for s in (1,-1):
            Rp=R.copy(); Rp[i//3,i%3]+=s*d; mf=ref(F.gen(sym,Rp,'cc-pvtz',ch)); mf.conv_tol=1e-11; mf.kernel(dm); dm=mf.make_rdm1()
            gd=mf.nuc_grad_method(); gd.grid_response=True; H[i]+=s*gd.kernel().ravel()/(2*d)
    return H
def grid(m,level):
    gr=dft.gen_grid.Grids(m); gr.level=level; gr.prune=None; gr.build(); return gr.coords,gr.weights
def fields(M,sg,R,X,G,vs):
    """F (len(vs),npts,3), f (len(vs),npts)"""
    n=len(R); d2=((X[:,None]-R[None])**2).sum(2); lw=np.log(M)-d2/sg**2; lw-=lw.max(1,keepdims=True); th=np.exp(lw); th/=th.sum(1,keepdims=True)
    FF=np.array([th@v for v in vs]); ff=np.array([sum(-.5*th[:,a]*(np.cross(ez,R[a]-X)@v[a]) for a in range(n)) for v in vs])
    for b in range(n):
        r=X-R[b]; z=np.exp(-((R-R[b])**2).sum(1)/(2*(sg+sg[b])**2)); R0=z@R/z.sum(); q=R-R0
        K=(z[:,None,None]*(q[:,:,None]*q[:,None,:])).sum(0)-(z*(q*q).sum(1)).sum()*np.eye(3); Ki=np.linalg.inv(K)
        t=-np.cross(r,.5*np.cross(ez,X-G)-np.cross(ez,r))*th[:,[b]]
        for i,v in enumerate(vs):
            u=Ki@(z[:,None]*np.cross(v,q)).sum(0); FF[i]+=th[:,[b]]*np.cross(u,r); ff[i]+=t@u
    return FF,ff
def ops(m,gr,R,sf,vs,G,blk=8000):
    X,W=gr; M=m.atom_mass_list() if MASS is None else MASS; sg=np.array([sf*F.VDW[m.atom_symbol(a)]*F.BOHR for a in range(m.natm)]); out=[0]*len(vs)
    for p in range(0,len(W),blk):
        x,w=X[p:p+blk],W[p:p+blk]; ao=dft.numint.eval_ao(m,x,deriv=1); FF,ff=fields(M,sg,R,x,G,vs)
        for i in range(len(vs)):
            a=ao[0].T@np.einsum('p,pc,cpm->pm',w,FF[i],ao[1:]); s=ao[0].T@((w*ff[i])[:,None]*ao[0]); out[i]=out[i]-.5*(a-a.T)+1j*BF*s
    return out
def main(name,basis,sfs,ox=0.,modes='all',iso=None,h=1e-2,level=4):
    global MASS
    t0=time.time(); F.calib(); at=Q.MOL[name].split(';'); sym=[x.split()[0] for x in at]; ch=F.CH.get(name,0); n=len(sym)
    R=np.array([[float(t) for t in x.split()[1:]] for x in at])*F.BOHR
    m0=gs.optimize(ref(F.gen(sym,R,'cc-pvtz',ch)),verbose=0); R=m0.atom_coords()
    M=np.array([ISO[(iso or {}).get(s,s)] for s in sym])*ME; R=R-(M@R)/M.sum(); G=np.array([ox,0,0]); MASS=M/ME if iso and 'H' in iso else None
    H=hess(sym,R,ch); H=(H+H.T)/2
    sm=np.sqrt(np.repeat(M,3)); H/=np.outer(sm,sm); V=[sm*np.tile(e,n) for e in np.eye(3)]+[sm*np.cross(e,R).ravel() for e in np.eye(3)]
    q=np.linalg.qr(np.array(V).T)[0]; Pj=np.eye(3*n)-q@q.T; w,L=np.linalg.eigh(Pj@H@Pj); k=np.argsort(abs(w))[6:]; k=k[np.argsort(w[k])]; w,L=w[k],L[:,k]; fr=np.sqrt(w)*219474.63
    print('\n####',name,iso,basis,'method',XC or 'HF','origin x',ox,'frequencies',np.round(fr,0),flush=True); print('geometry (A):',np.round(R/F.BOHR,4).tolist())
    sets=[('T',np.tile([1.,0,0],n)*sm/np.sqrt(M.sum()),np.tile([0,1.,0],n)*sm/np.sqrt(M.sum()),1.)] if modes=='all' else []; x=0
    while x<len(fr):
        y=x+1
        while y<len(fr) and abs(fr[y]-fr[x])<2.: y+=1
        if y-x>1:
            Ls=L[:,x:y]; Z=np.array([[np.cross(a.reshape(n,3),c.reshape(n,3)).sum(0)[2] for c in Ls.T] for a in Ls.T]); u,sv,_=np.linalg.svd(Z)
            if sv[0]>1e-4: a=Ls@u[:,0]; c=Ls@(Z.T@u[:,0]); c/=np.linalg.norm(c); sets.append((fr[x],a,c,np.cross(a.reshape(n,3),c.reshape(n,3)).sum(0)[2]))
        x=y
    if modes=='low': sets=sets[:1]
    m=F.gen(sym,R,basis,ch); no=m.nelectron//2; Bz=BF*ez; mf=rhfB(m,Bz,G); Co=mf.mo_coeff[:,:no]; Cv=mf.mo_coeff[:,no:]; D0=mf.make_rdm1()
    Si=np.linalg.pinv(m.intor('int1e_ovlp'),rcond=1e-10,hermitian=True); gr=grid(m,level); ZA=m.atom_charges(); res=[]
    print('nao',m.nao,'E %.6f'%mf.e_tot,'t %.0f s'%(time.time()-t0),flush=True)
    for f0,a,c,zt in sets:
        dv=[a/sm,c/sm]; sc=[np.linalg.norm(v) for v in dv]; ev=[(v/s).reshape(n,3) for v,s in zip(dv,sc)]; g=[0,0]; A={sf:np.zeros((2,2)) for sf in sfs}; dG={sf:{} for sf in sfs}
        for i in (0,1):
            for s in (1,-1):
                Rp=R+s*h*ev[i]; mp=F.gen(sym,Rp,basis,ch); X=gto.intor_cross('int1e_ovlp',m,mp); mfp=rhfB(mp,Bz,G,D0); Cp=mfp.mo_coeff[:,:no]
                u,_,vt=np.linalg.svd(Co.conj().T@X@Cp); g[i]=g[i]+s*(Cv.conj().T@X@(Cp@(vt.conj().T@u.conj().T)))/(2*h); D=mfp.make_rdm1(); gp=grid(mp,level)
                for sf in sfs:
                    A[sf][i]+=s*np.array([(-1j*np.sum(D.T*o)).real for o in ops(mp,gp,Rp,sf,ev,G)])/(2*h)
                    dG[sf][i]=dG[sf].get(i,0)+s*ops(m,gr,Rp,sf,[ev[1-i]],G)[0]/(2*h)
        fac=sc[0]*sc[1]*MP/zt/BF; T=lambda t:-t*fac; r=ev
        Bc=4*np.sum(g[0].conj()*g[1]).imag; nu=T(-BF*sum(ZA[I]*(r[0][I,0]*r[1][I,1]-r[0][I,1]*r[1][I,0]) for I in range(n)))
        if f0=='T': print('translation: B_xy/N_e = %.5f (must be 1 in magnitude)'%(Bc/BF*n/m.nelectron),flush=True)
        else: print('%s %.0f cm-1 zeta %+.4f nuclei %+.4f electrons %+.4f  g exact %+.4f   t %.0f s'%(name,f0,zt,nu,T(Bc),nu+T(Bc),time.time()-t0),flush=True)
        for sf in sfs:
            g0=ops(m,gr,R,sf,ev,G); da=A[sf][0,1]-A[sf][1,0]; gl=[g[i]-Cv.conj().T@g0[i]@Co for i in (0,1)]; lg=4*np.sum(gl[0].conj()*gl[1]).imag
            Fm=dG[sf][0]-dG[sf][1]-(g0[0]@Si@g0[1]-g0[1]@Si@g0[0]); cu=(1j*np.sum(D0.T*Fm)).real
            if f0=='T': print('    width %.2f Gamma part/N_e %.5f'%(sf,da/BF*n/m.nelectron)); continue
            print('    width %.2f: da %+.4f lag %+.4f curl %+.4f | sum %+.4f vs exact electrons %+.4f, closure error %+.4f | g PS %+.4f  missing(exact-da) %+.4f'%(sf,T(da),T(lg),T(cu),T(da+lg+cu),T(Bc),T(da+lg+cu-Bc),nu+T(da),T(Bc-da)),flush=True)
if __name__=='__main__':
    a=sys.argv; XC=next((x[3:] for x in a if x.startswith('xc=')),None); main(a[1],a[2],[float(x) for x in a[3].split(',') if x!='none'],float(a[4]) if len(a)>4 else 0.,a[5] if len(a)>5 else 'all',{'N':'15N'} if '15N' in a else {'H':'D'} if 'D' in a else None)
