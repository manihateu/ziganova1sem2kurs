import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng=np.random.default_rng(2)
# ---------- task 4
def model4(q,tau):
    t=tau
    Phi=np.array([[1,t,t*t/2],[0,1,t],[0,0,1.]])
    Q=q*np.array([[t**5/20,t**4/8,t**3/6],[t**4/8,t**3/3,t*t/2],[t**3/6,t*t/2,t]])
    return Phi,Q
H=np.array([[1.,0,0]])
def t4(q=1,R=1,tau=1,p0=10,T=60):
    Phi,Q=model4(q,tau); P=p0*np.eye(3); Pm=[P]; Pp=[P]
    for i in range(int(T/tau)):
        P=Phi@P@Phi.T+Q; Pm.append(P); K=P@H.T/(P[0,0]+R); P=P-K@H@P; Pp.append(P)
    return np.array(Pm),np.array(Pp),K.ravel()
def settle(P,tol=0.01):
    d=np.array([np.diag(p) for p in P]); s=d[-1]
    bad=np.where((np.abs(d-s)>tol*s).any(axis=1))[0]
    return bad[-1]+1 if len(bad) else 0
for kw in [{},{'q':0.1},{'q':10},{'R':0.1},{'R':10},{'p0':1},{'p0':100},{'tau':0.5},{'tau':2}]:
    Pm,Pp,K=t4(**kw); n=settle(Pp); print(kw,np.round(np.diag(Pm[-1]),3),np.round(np.diag(Pp[-1]),3),np.round(K,3),n*kw.get('tau',1))
# LDL check
Phi,Q=model4(2,1.7); t=1.7
G=np.array([[1,0,0],[5/(2*t),1,0],[10/(3*t*t),4/t,1]]); D=np.diag([2*t**5/20,2*t**3/48,2*t/9]); print('ldl',np.abs(G@D@G.T-Q).max())
# MC
def mc4(M=5000,N=30):
    Phi,Q=model4(1,1); L=np.linalg.cholesky(Q); x=np.sqrt(10)*rng.standard_normal((3,M)); xh=0*x; P=10*np.eye(3)
    for i in range(N):
        x=Phi@x+L@rng.standard_normal((3,M)); z=x[0]+rng.standard_normal(M)
        xh=Phi@xh; P=Phi@P@Phi.T+Q; K=P@H.T/(P[0,0]+1); xh=xh+K*(z-xh[0]); P=P-K@H@P
    e=x-xh; print('mc4',e.mean(1),e.var(1),np.diag(P),x.var(1))
    return
mc4()
fig,a=plt.subplots(3,2,figsize=(10,9))
Pm,Pp,_=t4(T=20); t=np.arange(21)
proc=[t**5/20+10*(1+t**2+t**4/4), t**3/3+10*(1+t**2), t+10]
Phi,Q=model4(1,1); x=np.zeros(3); xh=np.zeros(3); P=10*np.eye(3); X=[x]; Xh=[xh]; x=rng.normal(0,1,3); X=[x]
for i in range(20):
    x=Phi@x+rng.multivariate_normal(np.zeros(3),Q); z=x[0]+rng.standard_normal()
    xh=Phi@xh; P=Phi@P@Phi.T+Q; K=P[:,0]/(P[0,0]+1); xh=xh+K*(z-xh[0]); P=P-np.outer(K,P[0]); X.append(x); Xh.append(xh)
X=np.array(X); Xh=np.array(Xh)
for k,n in enumerate(['координата','скорость','ускорение']):
    a[k,0].semilogy(t,proc[k],label='процесс'); a[k,0].semilogy(t,Pp[:,k,k],label='ошибка оценки'); a[k,0].set_title('Дисперсия: '+n)
    a[k,1].plot(X[:,k],label='истина'); a[k,1].plot(Xh[:,k],'--',label='оценка'); a[k,1].set_title(n)
for b in a.ravel(): b.legend(); b.grid(); b.set_xlabel('t, c')
plt.tight_layout(); plt.savefig('task4.png',dpi=120)

# ---------- task 5
def model5(q,tau):
    F=np.array([[1,tau],[0,1.]]); q1=q*np.array([[tau**3/3,tau**2/2],[tau**2/2,tau]])
    Z=np.zeros((2,2)); return np.block([[F,Z],[Z,F]]),np.block([[q1,Z],[Z,q1]])
H5=np.array([[1.,0,0,0],[0,0,1,0]])
def cov(D,th,sD,sT):
    c,s=np.cos(th),np.sin(th); r=D*D*sT*sT
    return c*c*sD**2+s*s*r, s*s*sD**2+c*c*r, s*c*(sD**2-r)
PRED=False   # True: R считается по прогнозу, а не по измерению
def run5(sD,sT,M=2000,N=60,q=0.1,tau=1,x0=(1000,10,1000,-5)):
    Phi,Q=model5(q,tau); L=np.linalg.cholesky(Q); m0=np.array(x0,float); P0=np.diag([1e4,100,1e4,100.])
    x=m0+rng.standard_normal((M,4))*np.sqrt(np.diag(P0))
    X={k:np.tile(m0,(M,1)) for k in 'AB'}; P={k:np.tile(P0,(M,1,1)) for k in 'AB'}
    E={k:[] for k in 'AB'}; V={k:[] for k in 'AB'}; rho=[]; diff=0
    for i in range(N):
        x=x@Phi.T+rng.standard_normal((M,4))@L.T
        D=np.hypot(x[:,0],x[:,2])+sD*rng.standard_normal(M); th=np.arctan2(x[:,2],x[:,0])+sT*rng.standard_normal(M)
        z=np.stack([D*np.cos(th),D*np.sin(th)],1)
        xp=X["B"]@Phi.T   # прогноз
        r11,r22,r12=cov(np.hypot(xp[:,0],xp[:,2]),np.arctan2(xp[:,2],xp[:,0]),sD,sT) if PRED else cov(D,th,sD,sT); rho.append(np.mean(r12/np.sqrt(r11*r22)))
        for k in 'AB':
            X[k]=X[k]@Phi.T; P[k]=Phi@P[k]@Phi.T+Q
        # A: diagonal R
        R=np.zeros((M,2,2)); R[:,0,0]=r11; R[:,1,1]=r22
        K=P['A']@H5.T@np.linalg.inv(H5@P['A']@H5.T+R)
        X['A']+=np.einsum('mij,mj->mi',K,z-X['A']@H5.T); P['A']=P['A']-K@H5@P['A']
        # B: decorrelated, sequential scalar updates
        l=r12/r11; zz=[z[:,0],z[:,1]-l*z[:,0]]
        h=[np.tile(H5[0],(M,1)),H5[1]-l[:,None]*H5[0]]; d=[r11,r22-l*r12]
        Xb,Pb=X['B'].copy(),P['B'].copy()
        for j in range(2):
            Ph=np.einsum('mij,mj->mi',Pb,h[j]); s=np.sum(h[j]*Ph,1)+d[j]; k_=Ph/s[:,None]
            Xb+=k_*(zz[j]-np.sum(h[j]*Xb,1))[:,None]; Pb-=k_[:,:,None]*Ph[:,None,:]
        if i==0:
            Rf=R.copy(); Rf[:,0,1]=Rf[:,1,0]=r12
            Kf=P['B']@H5.T@np.linalg.inv(H5@P['B']@H5.T+Rf)
            diff=np.abs(X['B']+np.einsum('mij,mj->mi',Kf,z-X['B']@H5.T)-Xb).max()
        X['B'],P['B']=Xb,Pb
        for k in 'AB':
            E[k].append(np.sqrt(np.mean((x-X[k])**2,0))); V[k].append(np.sqrt(np.mean(np.diagonal(P[k],axis1=1,axis2=2),0)))
    return {k:np.array(E[k]) for k in 'AB'},{k:np.array(V[k]) for k in 'AB'},np.array(rho),diff
res={}
for sD,sT in [(5,0.001),(5,0.01),(5,0.03),(5,0.05),(20,0.01),(30,0.005)]:
    E,V,rho,diff=run5(sD,sT); res[(sD,sT)]=(E,V)
    print(sD,sT,'rho',round(rho[20:].mean(),2),'diff',diff,[(k,np.round(E[k][20:].mean(0),2),np.round(V[k][20:].mean(0),2)) for k in 'AB'])
E,V=res[(5,0.03)]
fig,a=plt.subplots(2,2,figsize=(10,7))
for j,(b,n) in enumerate(zip(a.ravel(),['x, м','vx, м/с','y, м','vy, м/с'])):
    b.plot(E['A'][:,j],label='вариант 1: фактическая'); b.plot(V['A'][:,j],':',label='вариант 1: расчётная фильтра'); b.plot(E['B'][:,j],label='вариант 2: фактическая')
    b.set_title('СКО ошибки '+n); b.set_xlabel('t, c'); b.set_yscale('log'); b.grid(); b.legend(fontsize=7)
plt.tight_layout(); plt.savefig('task5.png',dpi=120)
PRED=True
print('R по прогнозу')
for sT in [0.01,0.03,0.05]:
    E,V,rho,d=run5(5,sT); print(sT,[(k,np.round(E[k][20:].mean(0),2)) for k in 'AB'])
