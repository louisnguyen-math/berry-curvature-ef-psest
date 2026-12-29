"""Rotational factor g_par of PF3 with London orbitals. usage: python code/london_rotational_g.py aug-cc-pvtz,HF"""
import sys; from london_g import *
F.calib(); r,al=1.5609,97.57; s=2*r*np.sin(np.radians(al/2))/np.sqrt(3); z=np.sqrt(r*r-s*s); sym=['P','F','F','F']
R=np.array([[0,0,z]]+[[s*np.cos(t),s*np.sin(t),0] for t in (0,2*np.pi/3,4*np.pi/3)])*F.BOHR
M=np.array([MM.ISO[x] for x in sym])*MM.ME; R-=(M@R)/M.sum(); I=(M*(R[:,0]**2+R[:,1]**2)).sum()
for a in sys.argv[1:]:
    b,xc=a.split(','); t=time.time(); p=Pt(sym,R,b,xc); el=p.conn(np.cross([0,0,1.],R),2e-3); Z=p.m.atom_charges(); nu=MM.MP*(Z*(R[:,0]**2+R[:,1]**2)).sum()/I
    print('ROT',b,xc,'nuc %.4f el %.4f g_par %.4f'%(nu,2*MM.MP*el/I,nu-2*MM.MP*abs(el)/I),'%.0f s'%(time.time()-t),flush=True)
