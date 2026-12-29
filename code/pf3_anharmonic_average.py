"""Vibrational average of the magnetic moment in the state nu4=1. usage: python code/pf3_anharmonic_average.py PF3 cc-pvdz 5   (5: largest number of quanta)"""
import sys,ast,glob,itertools; from london_g import *
import scipy.sparse as sp, scipy.sparse.linalg as sl
name,basis=sys.argv[1:3]; iso={'N':'15N'} if '15N' in sys.argv else None; Nq=int(sys.argv[3])
sym,R0,M,fr,L=modes(name,iso,'HF'); n=len(sym); nm=len(fr); sm=np.sqrt(np.repeat(M,3)); w=fr/219474.63; d=.5
T=np.array([(L[:,k]/sm/np.sqrt(w[k])).reshape(n,3) for k in range(nm)]); Z=F.gen(sym,R0,'sto-3g',0).atom_charges()
o={}
for f in glob.glob('data/anh_%s_%s_*.npz'%(name,basis)):
    z=np.load(f); h={ast.literal_eval(str(k)):v for k,v in zip(z['hpoints'],z['hessians'])}
    for k,v in zip(z['points'],z['moments']): k=ast.literal_eval(str(k)); o[k]=(v,h.get(k))
def W(p):
    q=np.zeros(nm); 
    for k,s in p: q[k]+=s*d
    R=R0+np.einsum('k,kia->ia',q,T); v=list(T)+[np.cross(e,R) for e in np.eye(3)]
    nuc=np.array([.5*np.sum(Z*(R[:,0]*x[:,1]-R[:,1]*x[:,0])) for x in v]); tot=2*MM.MP*(nuc+EL*o[p][0])
    I=np.eye(3)*np.sum(M*(R*R).sum(1))-np.einsum('i,ia,ib->ab',M,R,R); return tot[:nm],np.linalg.solve(I,tot[nm:])
# sign of the electronic part: opposite to the nuclear one for a rotation about z
EL=1.; r0=o[()][0][nm+2]; EL=-1. if r0>0 else 1.
G={p:W(p) for p in o}; g0=G[()]; print('g_par(e) %.4f'%g0[1][2])
def poly(ix):
    f=lambda p:G[p][ix]; c={}; key=lambda *a:tuple(sorted(a))
    c[()]=f(())
    e=lambda k,s:f(((k,s),))
    for k in range(nm): c[(k,)]=(e(k,1)-e(k,-1))/(2*d); c[(k,k)]=(e(k,1)+e(k,-1)-2*f(()))/(2*d*d)
    h=lambda k,l,s,t:f(((k,s),(l,t)))
    for k in range(nm):
        for l in range(k):
            a,b,x,y=h(k,l,1,1),h(k,l,1,-1),h(k,l,-1,1),h(k,l,-1,-1); c[key(k,l)]=(a-b-x+y)/(4*d*d)
            c[key(k,l,l)]=((a+b-x-y)/4-(e(k,1)-e(k,-1))/2)/d**3; c[key(l,k,k)]=((a-b+x-y)/4-(e(l,1)-e(l,-1))/2)/d**3
    return c
m,Wr=poly(0),poly(1)
# basis
B=[b for b in itertools.product(range(Nq+1),repeat=nm) if sum(b)<=Nq]; ix={b:i for i,b in enumerate(B)}; N=len(B); n_=np.array(B)
def low(k):
    r,c,v=[],[],[]
    for b,i in ix.items():
        if b[k]: b2=list(b); b2[k]-=1; r.append(ix[tuple(b2)]); c.append(i); v.append(np.sqrt(b[k]))
    return sp.csr_matrix((v,(r,c)),shape=(N,N))
A=[low(k) for k in range(nm)]; q=[(a+a.T)/np.sqrt(2) for a in A]; ip=[(a-a.T)/np.sqrt(2) for a in A]   # ip = i p
Hh=[o[((k,1),)][1] for k in range(nm)]; Hm=[o[((k,-1),)][1] for k in range(nm)]; H0=o[()][1]
V3=np.array([(Hh[k]-Hm[k])/(2*d) for k in range(nm)]); V3=sum(V3.transpose(p) for p in itertools.permutations(range(3)))/6
V4d=np.array([(Hh[k]+Hm[k]-2*H0)/d**2 for k in range(nm)])       # phi_kkab
H=sp.diags((n_+.5)@w).tocsr(); V=sp.csr_matrix((N,N))
for a,b,c in itertools.combinations_with_replacement(range(nm),3):
    f=1/np.prod([np.prod(range(1,x+1)) for x in np.unique([a,b,c],return_counts=True)[1]]); V=V+f*V3[a,b,c]*(q[a]@q[b]@q[c])
done=set(); V_4=sp.csr_matrix((N,N))
for k in range(nm):
    for a in range(nm):
        for b in range(a,nm):
            t=tuple(sorted((k,k,a,b)))
            if t in done: continue
            done.add(t); cn=np.unique(t,return_counts=True)[1]; f=1/np.prod([np.prod(range(1,x+1)) for x in cn])
            val=V4d[k][a,b] if a!=b or a==k else .5*(V4d[k][a,a]+V4d[a][k,k]); V_4=V_4+f*val*(q[t[0]]@q[t[1]]@q[t[2]]@q[t[3]])
def op(c,B1,ordmax=3):   # sum over a of 1/2{c_a(q),B1_a}; B1 real antisymmetric (i p like)
    S=sp.csr_matrix((N,N)); X=0
    for a in range(len(B1)):
        P=sp.csr_matrix((N,N))
        for t,v in c.items():
            if len(t)>ordmax or abs(v[a])<1e-9: continue
            u=sp.identity(N,format='csr')
            for k in t: u=u@q[k]
            P=P+v[a]*u
        S=S+.5*(P@B1[a]+B1[a]@P)
    return S
pi=[]
for al in range(3):
    zt=np.array([[np.cross(L[:,a].reshape(n,3),L[:,b].reshape(n,3)).sum(0)[al] for b in range(nm)] for a in range(nm)])
    pi.append(sum((zt[a,b]*np.sqrt(w[b]/w[a])*(q[a]@ip[b]) for a in range(nm) for b in range(nm)),sp.csr_matrix((N,N))))
Pz=pi[2]
mp=[w[a]*ip[a] for a in range(nm)]
def run(lab,Hm_,om,rot):
    Mo=op(m,mp,om)
    if rot: Mo=Mo-op({t:v for t,v in Wr.items() if len(t)},pi,rot)
    # degenerate pair of states with largest nu4=1 weight
    i0=[ix[tuple(1 if j==k else 0 for j in range(nm))] for k in lowpair]
    if (abs(Hm_-sp.diags(Hm_.diagonal()))).sum()<1e-12: U=np.zeros((N,2)); U[i0[0],0]=U[i0[1],1]=1; E=[Hm_[i0[0],i0[0]]]*2
    else:
        ev,X=np.linalg.eigh(Hm_.toarray()); wt=(X[i0]**2).sum(0); j=np.argsort(-wt)[:2]; U=X[:,j]; E=ev[j]; g_=ev[0]; lab+=' fund %.1f split %.3f wt %.2f'%((E[0]-g_)*219474.63,(E[1]-E[0])*219474.63,wt[j[0]])
    a=(U.T@(Mo@U))[0,1]; b=(U.T@(Pz@U))[0,1]; print('%-60s <pi> %.4f  g=M/pi %.4f  '%(lab,b,a/b),flush=True); return a/b
lowpair=[k for k in range(nm) if any(abs(fr[k]-f)<2 for f in [pairs(fr,L,n)[0][0] if name!='CH4' else fr[0]])][:2]; print('freq',fr.round(1),'pair',lowpair,'N',N)
run('harmonic, linear moment',H,1,0); run('harmonic, cubic moment',H,3,0); run('harmonic, cubic moment, rotation',H,3,3)
run('V3+V4, linear moment',H+V+V_4,1,0); run('V3+V4, cubic moment',H+V+V_4,3,0); run('V3+V4, cubic moment, rotation',H+V+V_4,3,3)
