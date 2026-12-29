"""Vibration-rotation MVCD of a spherical-top fundamental, exact sum over M. Upper state |(R,l=1)J' M'>, lower |R M>; R conserved.
moment operator: m = gR*(J - zeta*l) + gv*zeta*l = gR*R + [gR(1-zeta)+gv*zeta]*l. First moment of (sigma+ - sigma-) /2, per band and per R-branch line"""
import numpy as np
from sympy.physics.wigner import clebsch_gordan as CG
from sympy import S
def geff(gR,gv,z): return gR*(1-z)+gv*z
def band(R,gR,ge,lines):
    num=den=0
    for J in lines:
        if J<0 or J<abs(R-1): continue
        # Lande projection of gR*R+ge*l on J
        gp=0 if J==0 else gR*(J*(J+1)+R*(R+1)-2)/(2*J*(J+1))+ge*(J*(J+1)+2-R*(R+1))/(2*J*(J+1))
        for M in range(-R,R+1):
            for q in (1,-1):
                if abs(M+q)>J: continue
                w=float(CG(S(R),S(1),S(J),S(M),S(q),S(M+q)))**2; num+=q*w*(gp*(M+q)-gR*M); den+=w
    return num/den
for gv,l in ((.6402,'with the missing force'),(-1.6667,'published Gamma alone')):   # g of nu4 from vibrational_g.py
    z=.4469; g=geff(.3133,gv,z); Rb=[band(R,.3133,g,(R+1,)) for R in range(5)]
    form=[.3133+(J+2)/(2*(J+1))*z*(gv-.3133) for J in range(5)]
    print('%-24s lines R(0)-R(4)'%l,np.round(Rb,3),'mean %.3f'%np.mean(Rb),' Eq. (31)',np.round(form,3),' measured mean 0.44')
