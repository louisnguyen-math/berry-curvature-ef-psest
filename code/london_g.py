"""Total vibrational g factor with London orbitals.  d(Omega_12)/dB = d1 Omega_2B - d2 Omega_1B  (closedness of the Berry curvature on nuclear space x field).
Independent of vibrational_g.py. usage: london_g.py MOL basis [xc] [15N]"""
import sys
import numpy as np, time, os, warnings; warnings.filterwarnings('ignore')
import vibrational_g as MM, field_curvature as F, missing_response as Q
from pyscf import gto, scf, dft
from pyscf.prop import nmr
import pyscf.prop.nmr.rhf
from pyscf.geomopt import geometric_solver as gs
def _gen_vind(mf,C,occ):
    """as in pyscf.prop.nmr.rhf, but for any number of field directions; the original fails when a direction converges early"""
    vresp=mf.gen_response(singlet=True,hermi=2); Co=C[:,occ>0]; no=Co.shape[1]; nmo=C.shape[1]
    def vind(x):
        d=np.array([C@(2*y)@Co.T for y in x.reshape(-1,nmo,no)]); d=d-d.transpose(0,2,1)
        return np.einsum('xpq,pi,qj->xij',vresp(d),C,Co,optimize=True).ravel()
    return vind
nmr.rhf.gen_vind=_gen_vind
def ref(m,xc,dm=None):
    mf=scf.RHF(m) if xc=='HF' else dft.RKS(m)
    if xc!='HF': mf.xc=xc; mf.grids.level=5
    mf.conv_tol=1e-12; mf.conv_tol_grad=1e-8; mf.max_memory=5500; mf.kernel(dm); return mf
def modes(name,iso,xc='HF'):
    f='data/%s%s_%s.npz'%(name,'15N' if iso else '',xc.replace('*','')) 
    if os.path.exists(f): d=np.load(f); return list(d['sym']),d['R'],d['M'],d['fr'],d['L']
    MM.XC=None if xc=='HF' else xc
    at=Q.MOL[name].split(';'); sym=[x.split()[0] for x in at]; R=np.array([[float(t) for t in x.split()[1:]] for x in at])*F.BOHR
    R=gs.optimize(MM.ref(F.gen(sym,R,'cc-pvtz',0)),verbose=0).atom_coords(); M=np.array([MM.ISO[(iso or {}).get(s,s)] for s in sym])*MM.ME; R=R-(M@R)/M.sum()
    H=MM.hess(sym,R,0); H=(H+H.T)/2; n=len(sym); sm=np.sqrt(np.repeat(M,3)); H/=np.outer(sm,sm)
    V=[sm*np.tile(e,n) for e in np.eye(3)]+[sm*np.cross(e,R).ravel() for e in np.eye(3)]; q=np.linalg.qr(np.array(V).T)[0]; P=np.eye(3*n)-q@q.T
    w,L=np.linalg.eigh(P@H@P); k=np.argsort(abs(w))[6:]; k=k[np.argsort(w[k])]; fr=np.sqrt(w[k])*219474.63; L=L[:,k]
    np.savez(f,sym=np.array(sym),R=R,M=M,fr=fr,L=L); return sym,R,M,fr,L
def pairs(fr,L,n):
    out=[];x=0
    while x<len(fr):
        y=x+1
        while y<len(fr) and abs(fr[y]-fr[x])<2: y+=1
        if y-x>1:
            Ls=L[:,x:y]; Z=np.array([[np.cross(a.reshape(n,3),c.reshape(n,3)).sum(0)[2] for c in Ls.T] for a in Ls.T]); u,sv,_=np.linalg.svd(Z)
            a=Ls@u[:,0]; c=Ls@(Z.T@u[:,0]); c/=np.linalg.norm(c); out.append((fr[x],a,c,np.cross(a.reshape(n,3),c.reshape(n,3)).sum(0)[2]))
        x=y
    return out
class Pt:
    """state and its field derivative at one geometry"""
    def __init__(s,sym,R,basis,xc,dm=None,gauge=None):
        s.sym,s.R,s.basis,s.xc=sym,R,basis,xc; m=s.m=F.gen(sym,R,basis,0); mf=s.mf=ref(m,xc,dm); s.C=mf.mo_coeff; s.no=m.nelectron//2
        N=(nmr.RHF if xc=='HF' else nmr.RKS)(mf); N.verbose=0; N.cphf=True; N.conv_tol=1e-8; N.gauge_orig=gauge
        s.U=N.solve_mo1()[0][2]; s.gauge=gauge            # z component, "imaginary part"
        if gauge is None:
            r=m.intor('int1e_r'); A=np.repeat(m.atom_coords(),[b[3]-b[2] for b in m.aoslice_by_atom()],0)
            S1=.5*( (A[:,0][:,None]*r[1]-A[:,1][:,None]*r[0]) - (A[:,0][None]*r[1]-A[:,1][None]*r[0]) )
            P=N.get_ovlp(m)[2]; s.sg=np.sign(np.sum(S1*P)); assert abs(S1*s.sg-P).max()<1e-8,(abs(S1-P).max(),abs(S1+P).max())
            s.A=A
    def conn(s,v,h):
        """Omega_vB = 4 sum_i Im< d_v phi_i | Q | d_B phi_i >"""
        out=0; Co=s.C[:,:s.no]; S0=s.m.intor('int1e_ovlp'); D=s.mf.make_rdm1()
        for q in (1,-1):
            mp=F.gen(s.sym,s.R+q*h*v,s.basis,0); mfp=ref(mp,s.xc,D); Cp=mfp.mo_coeff[:,:s.no]
            X=gto.intor_cross('int1e_ovlp',mp,s.m); W=Cp.T@X@Co; u,_,vt=np.linalg.svd(W); Cp=Cp@(u@vt)
            Sx=Cp.T@X@Co; a=np.sum((Cp.T@X@s.C)*s.U.T)
            pB=s.C@s.U; B0=Co.T@S0@pB                                # <occ|phi^B>
            if s.gauge is None:
                r=gto.intor_cross('int1e_r',mp,s.m); K=s.sg*(-.5)*(s.A[:,0][None]*r[1]-s.A[:,1][None]*r[0]); a+=np.sum((Cp.T@K@Co)*np.eye(s.no))
                r=s.m.intor('int1e_r'); K=s.sg*(-.5)*(s.A[:,0][None]*r[1]-s.A[:,1][None]*r[0]); B0=B0+Co.T@K@Co
            a-=np.sum(Sx*B0.T)
            out+=q*a/(2*h)
        return 4*out
def curl(sym,R,basis,xc,e1,e2,h,D=None,gauge=None,H=None):
    """d/dB of Omega_12 for unit displacement directions e1,e2"""
    H=H or h; t=0
    for (i,j,sg) in ((e1,e2,1),(e2,e1,-1)):
        for q in (1,-1): t+=sg*q*Pt(sym,R+q*H*i,basis,xc,D,gauge).conn(j,h)/(2*H)
    return t
if __name__=='__main__':
    name,basis=sys.argv[1:3]; xc=sys.argv[3] if len(sys.argv)>3 else 'HF'; iso={'N':'15N'} if '15N' in sys.argv else None; mx=next((a[2:] for a in sys.argv if a.startswith('m=')),'HF')
    t0=time.time(); F.calib(); sym,R,M,fr,L=modes(name,iso,mx); n=len(sym); sm=np.sqrt(np.repeat(M,3)); D=ref(F.gen(sym,R,basis,0),xc).make_rdm1(); Z=F.gen(sym,R,basis,0).atom_charges()
    g=np.zeros(3) if 'cg' in sys.argv else None
    if 'T' in sys.argv: a=np.tile([1.,0,0],(n,1));b=np.tile([0,1.,0],(n,1)); print('sum rule',curl(sym,R,basis,xc,a,b,2e-3,D,g)/Z.sum(),flush=True)
    for f0,a,c,zt in pairs(fr,L,n)[:1 if 'low' in sys.argv else 9]:
        d=[(a/sm).reshape(n,3),(c/sm).reshape(n,3)]; sc=[np.linalg.norm(x) for x in d]; e=[x/s for x,s in zip(d,sc)]
        nu=sum(Z[i]*(d[0][i,0]*d[1][i,1]-d[0][i,1]*d[1][i,0]) for i in range(n))*MM.MP/zt
        el=curl(sym,R,basis,xc,*e,1e-2,D,g)*sc[0]*sc[1]*MM.MP/zt
        print(name,basis,xc,'mode %.0f zeta %.4f nuclei %.4f electrons -%.4f (raw %.4f)  g %.4f  %.0f s'%(f0,zt,nu,abs(el),el,nu-abs(el),time.time()-t0),flush=True)
