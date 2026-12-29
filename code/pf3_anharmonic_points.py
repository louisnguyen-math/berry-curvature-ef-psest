"""AAT m_a(q) and rotational moments G_zb(q) on a grid of normal-coordinate displacements; HF cubic/quartic force field.
usage: python code/pf3_anharmonic_points.py PF3 cc-pvdz x part nparts"""
import sys; from london_g import *
name,basis,iso,part,npart=sys.argv[1],sys.argv[2],({'N':'15N'} if sys.argv[3]=='15N' else None),int(sys.argv[4]),int(sys.argv[5])
F.calib(); sym,R0,M,fr,L=modes(name,iso,'HF'); n=len(sym); nm=len(fr); sm=np.sqrt(np.repeat(M,3)); w=fr/219474.63
T=np.array([(L[:,k]/sm/np.sqrt(w[k])).reshape(n,3) for k in range(nm)]); d=.5
pts=[()]+[((k,s),) for k in range(nm) for s in (1,-1)]+[((k,s),(l,t)) for k in range(nm) for l in range(k) for s in (1,-1) for t in (1,-1)]
D=ref(F.gen(sym,R0,basis,0),'HF').make_rdm1(); t0=time.time(); out={}
for p in pts[part::npart]:
    R=R0+sum((s*d*T[k] for k,s in p),np.zeros((n,3))); P=Pt(sym,R,basis,'HF',D); v=list(T)+[np.cross(e,R) for e in np.eye(3)]; r=[]
    for x in v: s=np.linalg.norm(x); r.append(P.conn(x/s,5e-3)*s)
    H=None
    if len(p)<2: H=P.mf.Hessian().kernel().transpose(0,2,1,3).reshape(3*n,3*n); g=P.mf.nuc_grad_method().kernel(); TT=T.reshape(nm,-1); H=TT@H@TT.T
    out[p]=(np.array(r),H); print(p,'%.0f'%(time.time()-t0),flush=True)
ks=list(out); hk=[k for k in ks if out[k][1] is not None]
np.savez('data/anh_%s_%s_%d.npz'%(name,basis,part),points=np.array([repr(k) for k in ks]),moments=np.array([out[k][0] for k in ks]),hpoints=np.array([repr(k) for k in hk]),hessians=np.array([out[k][1] for k in hk])); print('DONE')
