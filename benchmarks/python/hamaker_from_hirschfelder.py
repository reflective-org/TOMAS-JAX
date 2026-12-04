"""London-route Hamaker constants A = pi^2 C rho^2 from Hirschfelder, Curtiss & Bird (1954) data."""
import numpy as np
kB=1.380649e-23; NA=6.02214076e23; eV=1.602176634e-19; T=298.0
erg=1e-7; cm=1e-2; A_=1e-10
def LJ_C(epsK,sigA): return 4*epsK*kB*(sigA*A_)**6          # J m^6
rows=[]
def add(route,C,rho,inputs):
    A=np.pi**2*C*rho**2
    rows.append(dict(route=route,A_J=A,A_over_kT_298=A/(kB*T),C_J_m6=C,inputs=inputs))
    print(f"{route:62s} C={C:.3e} J m6  A={A:.3e} J  A/kT={A/(kB*T):.1f}")
rho_w=997/0.018015*NA   # m^-3
print("rho_water =",rho_w,"m^-3")
# (1) water
add("H2O LJ-type: Stockmayer B(T) eps/k=380,sig=2.65 (T3.10-1), C=4 eps sig^6",LJ_C(380,2.65),rho_w,"380 K,2.65 A")
add("H2O Stockmayer JT: 373 K, 2.68 A (T3.10-3)",LJ_C(373,2.68),rho_w,"373 K,2.68 A")
add("H2O Krieger visc: 230.9 K, 2.824 A (T8.6-1; includes dipole term)",LJ_C(230.9,2.824),rho_w,"230.9 K,2.824 A")
# London: C = 3/4 alpha'^2 I  with alpha' volume polarizability (cgs = SI volume m^3), I in J
alpha_w=1.48e-24*cm**3   # cm^3 -> m^3 : 1.48e-30 m^3 (= alpha_SI/(4 pi eps0))
for I_eV,lab in((18.0,"h nu0=18 V (T13.5-1)"),(12.6,"I=12.6 eV, external water IP")):
    C=0.75*alpha_w**2*I_eV*eV
    add(f"H2O London 3/4 alpha^2 I, {lab}",C,rho_w,f"alpha=1.48e-30 m3, I={I_eV} eV")
print("check cgs: 3/4 a^2 hv =",0.75*(1.48e-24)**2*18*eV/erg,"erg cm6 (book 47e-60)")
# Slater-Kirkwood (13.3-31) cgs, like molecules: c = 3/4 e^2 sqrt(a0) alpha^{3/2} sqrt(n)
e2=(4.80320e-10)**2; a0=0.5292e-8; al=1.48e-24
for n in (8,):
    c=1.5*e2*np.sqrt(a0)*al*al/(2*np.sqrt(al/n))
    C=c*erg*cm**6
    print("SK cgs c =",c,"erg cm6")
    add(f"H2O Slater-Kirkwood Eq13.3-31, n0={n} outer electrons",C,rho_w,"alpha=1.48e-24 cm3, n0=8 (n0 NOT tabulated in book)")
# Kirkwood-Muller / LJ Eq 13.3-30 like: c=12 m c^2 alpha chi ; chi_m(H2O) external -12.96e-6 cm3/mol
m=9.1093837e-28; cl=2.99792458e10
chi=12.96e-6/NA
c=12*m*cl**2*al*chi
add("H2O Eq13.3-30 (12 m c^2 alpha chi), chi external -12.96e-6 cm3/mol",c*erg*cm**6,rho_w,"chi NOT in book")
# (2) H2SO4/H2O mixtures. H2SO4 is not in the book.
# proxy C for H2SO4:
C_w_ref=LJ_C(380,2.65)               # water proxy (visc-free LJ-type)
C_w_lon=0.75*alpha_w**2*18*eV
C_so2_lj=LJ_C(252,4.290)             # T I-A
alpha_so2=3.72e-30
C_so2_lon=0.75*alpha_so2**2*12.3*eV  # IP 12.3 eV external
print("C: so2 LJ",C_so2_lj,"so2 London(ext IP)",C_so2_lon,"water LJ",C_w_ref,"water London",C_w_lon)
M_a,M_w=98.079,18.015
rho_mix={60:1498.7,65:1551.0,70:1610.5,75:1669.2}
def mix(wt,Ca,Cw,lab):
    rho=rho_mix[wt]
    na=rho*wt/100/(M_a/1000)*NA; nw=rho*(1-wt/100)/(M_w/1000)*NA
    Caw=np.sqrt(Ca*Cw)   # Eq 13.3-29
    S=Ca*na*na+2*Caw*na*nw+Cw*nw*nw
    A=np.pi**2*S
    rows.append(dict(route=f"H2SO4/H2O {wt}wt% [{lab}]",A_J=A,A_over_kT_298=A/(kB*T),C_J_m6=np.nan,
        inputs=f"rho={rho} kg/m3; C_acid={Ca:.2e}, C_w={Cw:.2e}"))
    print(f"{wt}wt% {lab:34s} A={A:.3e} J A/kT={A/(kB*T):.1f}")
for wt in (60,75):
    mix(wt,C_so2_lj,C_w_ref,"acid=SO2 LJ(visc), water=LJ-type 380K")
    mix(wt,C_so2_lon,C_w_lon,"acid=SO2 London(ext IP), water London")
    mix(wt,C_w_ref,C_w_ref,"acid=water LJ (all water-like)")
    mix(wt,C_so2_lj*2,C_w_ref,"acid=2xSO2 LJ (bigger molecule, crude)")
print("refs: chan2001 6.4e-20 (kT ratio",6.4e-20/(kB*T),") ; alam 7.7e-19 (",7.7e-19/(kB*T),"); Lifshitz water 3.7e-20 (",3.7e-20/(kB*T),")")
import json; json.dump(rows,open("/private/tmp/claude-501/s/886398766959/scratchpad/hamaker_rows.json","w"),indent=1,default=float)
