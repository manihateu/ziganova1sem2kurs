import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def kalman(Phi,Q,H,R,x0,P0,N,z=None,u=0,Ran=None):
    x=x0.copy(); P=P0.copy(); X=[x]; Pp=[P0]; Pm=[P0]
    for i in range(1,N+1):
        x=Phi@x+u; P=Phi@P@Phi.T+Q; Pm.append(P)
        r=R if Ran is None else Ran.get(i,R)
        K=P@H.T/(H@P@H.T+r).item()
        if z is not None: x=x+(K@(z[i]-H@x)).ravel()
        P=P-K@H@P; X.append(x); Pp.append(P)
    return np.array(X),np.array(Pm),np.array(Pp)

def settle(P,tol=0.01):
    d=np.array([np.diag(p) for p in P]); s=d[-1]
    bad=np.where((np.abs(d-s)>tol*s).any(axis=1))[0]
    return (bad[-1]+1 if len(bad) else 0), s

rng=np.random.default_rng(1)
# --- task 2
def t2(s2,R,tau=1.0,P0=10.0,N=200,**kw):
    return kalman(np.eye(1),np.array([[s2*tau]]),np.eye(1),R,np.zeros(1),np.array([[P0]]),N,**kw)
print('TASK2')
for s2,R in [(1,1),(0.1,1),(10,1),(1,0.1),(1,10),(10,10),(0.1,0.1)]:
    _,Pm,Pp=t2(s2,R); n,s=settle(Pp); print(s2,R,s2/R,'P-',Pm[-1,0,0],'P+',s[0],'K',s[0]/R,'n',n)
_,_,Pa=t2(1,1,N=30,Ran={15:1e12}); _,_,Pe=t2(1,1,N=30,Ran={15:0.0})
print('anom',Pa[14:20,0,0]); print('exact',Pe[14:20,0,0])
# Monte Carlo task2
def mc2(M=5000,N=30,u=2.0,s2=1,R=1,P0=10):
    x=rng.normal(0,np.sqrt(P0),M); xh=np.zeros(M); P=P0; E=[]; 
    for i in range(1,N+1):
        x=x+u+rng.normal(0,np.sqrt(s2),M); z=x+rng.normal(0,np.sqrt(R),M)
        P+=s2; K=P/(P+R); xh=xh+u; xh=xh+K*(z-xh); P*=1-K; e=x-xh; E.append((e.mean(),e.var()))
    return E[-1],P
print('mc2',mc2())
# --- task 3
def model(q,tau):
    Phi=np.array([[1,tau],[0,1.]]); Q=q*np.array([[tau**3/3,tau**2/2],[tau**2/2,tau]]); return Phi,Q
H=np.array([[1.,0]])
def t3(q=1,R=1,tau=1,p0=10,T=100):
    Phi,Q=model(q,tau); return kalman(Phi,Q,H,R,np.array([0,1.]),p0*np.eye(2),int(T/tau))
print('TASK3')
for kw in [{},{'q':0.1},{'q':10},{'R':0.1},{'R':10},{'p0':1},{'p0':100},{'tau':0.5},{'tau':2}]:
    _,Pm,Pp=t3(**kw); n,s=settle(Pp); tau=kw.get('tau',1)
    K=Pp[-1]@H.T/kw.get('R',1)
    print(kw,'P-',np.diag(Pm[-1]),'P+',s,'K',K.ravel(),'n',n,'t',n*tau)
def mc3(M=5000,N=30,q=1,R=1,tau=1,p0=10):
    Phi,Q=model(q,tau); L=np.linalg.cholesky(Q)
    x=np.array([[0],[1.]])+np.sqrt(p0)*rng.standard_normal((2,M)); xh=np.tile([[0],[1.]],M); P=p0*np.eye(2); E=[]
    for i in range(N):
        x=Phi@x+L@rng.standard_normal((2,M)); z=H@x+np.sqrt(R)*rng.standard_normal((1,M))
        xh=Phi@xh; P=Phi@P@Phi.T+Q; K=P@H.T/(H@P@H.T+R); xh=xh+K@(z-H@xh); P=P-K@H@P
        e=x-xh; E.append((e.mean(1),e.var(1),np.diag(P),x.var(1)))
    return E
E=mc3(); print('mc3 mean,var,P,varx',E[-1])
# plots
fig,a=plt.subplots(1,2,figsize=(10,3.8))
for s2,R in [(0.1,1),(1,1),(10,1),(1,10)]:
    _,_,Pp=t2(s2,R,N=20); a[0].plot(Pp[:,0,0],marker='.',label=f'σ²={s2}, R={R}')
a[0].set_title('Дисперсия ошибки P(t+)'); a[1].plot(Pa[:,0,0],label='R(15)→∞'); a[1].plot(Pe[:,0,0],label='R(15)=0'); a[1].set_title('Особое измерение при i = 15 (σ²=R=1)')
for b in a: b.set_xlabel('i'); b.legend(); b.grid()
plt.tight_layout(); plt.savefig('/mnt/user-data/outputs/task2.png',dpi=130)
fig,a=plt.subplots(2,2,figsize=(10,7))
_,_,Pp=t3(T=20); t=np.arange(21)
for k,n in enumerate(['координата x','скорость v']):
    a[0,k].semilogy(t,[1*s**3/3+10*(1+s*s) if k==0 else 10+s for s in t],label='дисперсия процесса')
    a[0,k].semilogy(t,Pp[:,k,k],label='дисперсия ошибки оценки'); a[0,k].set_title(n)
Phi,Q=model(1,1); x=np.array([0,1.]); X=[x]
for i in range(30): x=Phi@x+rng.multivariate_normal([0,0],Q); X.append(x)
X=np.array(X); z=X[:,0]+rng.standard_normal(31)
Xh,_,_=kalman(Phi,Q,H,1,np.array([0,1.]),10*np.eye(2),30,z=z.reshape(-1,1))
a[1,0].plot(X[:,0],label='истина'); a[1,0].plot(z,'.',label='измерения'); a[1,0].plot(Xh[:,0],'--',label='оценка')
a[1,1].plot(X[:,1],label='истина'); a[1,1].plot(Xh[:,1],'--',label='оценка')
for b in a.ravel(): b.set_xlabel('t, c'); b.legend(); b.grid()
plt.tight_layout(); plt.savefig('/mnt/user-data/outputs/task3.png',dpi=130)
