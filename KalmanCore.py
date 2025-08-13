#Contains the core functions for the Opt Kalman smoother Class
# and some helper functions to produce Q & R Matrices
# as well as functions for running experiments

import numpy as np
import numpy.linalg as nla
import matplotlib.pyplot as plt

NHO = {'sm': 0.05, 'med' : 0.15, 'lg':0.25, 'xlg':0.5} 
LIND = {'sm': 0.1, 'med' : 0.3, 'lg':0.5, 'xlg':1} 

def NoiseType(level, prob):
    if prob == "NHO":
        return NHO[level]
    elif prob == "LIN":
        return LIND[level]
    else:
        return None

def QRGenB(rate,N, dt): #B = brownian motion
    Q = np.zeros((2*N,2*N))
    for i in range(0,2*N,2):
        Q[i:i+2,i:i+2] = np.array([[dt, (1/2)*dt**2],[(1/2)*dt**2,(1/3)*dt**3]])
    R = ((1/rate)**2 )*np.eye(N)
    return Q,R

def QRGen(Qrate, Rrate, Nq, Nr):
    if Qrate == 0 :
        Q = np.eye(Nq)
    else:
        Q = (1/Qrate**2)* np.eye(Nq)
    R = (1/Rrate**2)* np.eye(Nr)
    return Q,R

def QGenStoch3D(dt,Nrate):
    Q3d = (1/Nrate**2 )*np.array([[dt, (dt**2)/2, (dt**3)/6],
                                  [(dt**2)/2, (dt**3)/3, (dt**4)/8],
                                  [(dt**3)/6,(dt**4)/8, (dt**5)/20]])
    return Q3d  

#helper functions
def g(X, dt): 
    mat = np.array([[1,0], [dt,1]])
    soln  = np.zeros_like(X)
    for i in range(0,len(X),2):
        x = X[i:(i+2)]
        soln[i:(i+2)] = np.matmul(mat,x.transpose())
    return soln

def h(x): 
    return x[1::2]

def gxD(x,dt): 
    tot = len(x)
    mat = np.array([[1,0], [dt,1]])
    Gks = np.eye((tot))
    for i in range(0,tot,2):
        Gks[i:i+2,i:i+2] = mat
    return Gks

def hxD(X, dim=2):
    n = len(X)//dim
    HKs = np.zeros((n,len(X)))
    for i in range(n):
        HKs[i, i*dim: i*dim +2] = np.array([0,1])
    return HKs


def F(X,w,z, dt):
    y1 = g(X, dt) - w 
    y2 = h(X) - z 
    return y1, y2

def NablaF(X, dt):

    return gxD(X,dt),hxD(X)


#helper functions for DMP and LS
def Rho(Y1,Y2,Qinv,Rinv):
    Out = np.matmul(np.matmul(np.transpose(Y1), Qinv), Y1) + np.matmul(np.matmul(np.transpose(Y2), Rinv), Y2)
    return (1/2)*Out

def fTilde(d,x,w,z,Q,R, dt, f_funct = F, nf_funct = NablaF):
    gx,hx = f_funct(x,w,z, dt)
    gxd,hxd = nf_funct(x, dt)
    Gs =  gx + np.matmul(gxd,d) 
    Hs = hx + np.matmul(hxd,d)
    y = Rho(Gs, Hs, Q, R) #Rho(F(x) + dF(x)^T * d)
    return y

def LineSearch(X,d,w,z,Q,R, dt, wordy = False, f_funct=F, nf_funct = NablaF):
    l = 0.5
    gamma = 1
    K = 0.001
    go,ho = f_funct(X,w,z, dt)
    objOld = Rho(go,ho,Q,R)
    Diff = fTilde(d,X,w,z,Q,R, dt, f_funct = f_funct, nf_funct = nf_funct) - objOld
    gc,hc = f_funct((X + d),w,z, dt)
    leftSide = Rho(gc,hc,Q,R)
    rightSide = objOld + K*Diff
    s = 0
    # if wordy:
    #     print("-------------------LineSearch-------------------")
    #     print("objOld", objOld)
    #     print("Diff =", Diff)
    #     print("LHS:",leftSide)
    #     print("RHS:", rightSide)
    while leftSide >= rightSide and s<50: 
        gamma = l**s
        g,h= f_funct((X + gamma *d),w,z, dt)
        leftSide = Rho(g,h,Q,R)
        rightSide = objOld + K*gamma*Diff
        s = s+1 # Counter
    if wordy:
        print(s, "of 50")
    newX = X + gamma*d
    g,h = f_funct(newX,w,z, dt)
    obj = Rho(g,h,Q,R)
    tinfo = [objOld, Diff, leftSide,rightSide, s,gamma, obj]
    if wordy:
        print("New rho(f(X+y*d)) =",obj)
    return newX, tinfo
    
def DirectionMinProb(X,w,z,Qinv,Rinv,dt, n=2, wordy = False, f_funct = F, nf_funct = NablaF): 
    gX, hX = f_funct(X,np.zeros_like(w),np.zeros_like(z), dt)
    W = w - gX
    Z = z - hX 
    G,H = nf_funct(X, dt)  

    LHS = (np.matmul(np.matmul(np.transpose(G),Qinv),G) + np.matmul(np.matmul(np.transpose(H),Rinv),H)) 
    RHS = (np.matmul(np.matmul(np.transpose(G),Qinv),W)  + np.matmul(np.matmul(np.transpose(H),Rinv),Z))
    try:
        direction = np.linalg.solve(LHS,RHS)
    except:
        direction = np.linalg.lstsq(LHS,RHS)[0]
        print("not exact")
    go,ho = f_funct(X,w,z, dt)
    objOld = Rho(go,ho,Qinv,Rinv)
    Diff = fTilde(direction,X,w,z,Qinv,Rinv, dt, f_funct = f_funct, nf_funct = nf_funct) - objOld
    if Diff >= 0:
        if True: #wordy:
            print("Direction incorrect")
    return direction

def update(X,w,z,Q,R,dt, num=5, dim=2, wordy=False, DMP = DirectionMinProb, 
           LS = LineSearch, f_funct = F, nf_funct = NablaF):   
    Xsaved = [X] 
    newX = X
    traceInfo = []
    Qinv = np.linalg.inv(Q)
    #print(Qinv)
    Rinv = np.linalg.inv(R) 
    if num >= 1:
        for j in range(num):
            if wordy:
                print("ROUND",j)
                
            g,h = f_funct(newX,w,z, dt)
            if wordy:
                print("g:", np.size(g), "\n h:", np.size(h), "Qsize is:", np.size(Q), "Rsize is:", np.size(R))
            obj = Rho(g,h,Qinv,Rinv) 
            if wordy:
                print("obj", obj)
            if j ==0:
                d = DMP(newX,w,z,Q,R,dt,dim, False,f_funct = f_funct, nf_funct = nf_funct)
                newX, tinfo = LS(newX,d,w,z,Qinv,R, dt, False,f_funct = f_funct, nf_funct = nf_funct)
            else:
                d = DMP(newX,w,z,Q,R,dt,dim, False,f_funct = f_funct, nf_funct = nf_funct)
                newX, tinfo = LS(newX,d,w,z,Qinv,R, dt, wordy,f_funct = f_funct, nf_funct = nf_funct)
            if wordy:
                print("shape of d is:", np.shape(d))
                print("shape of X is:", np.shape(newX))
            
            traceInfo.append(tinfo)
            Xsaved.append(newX)
    else:
        err = 1000
        j = 0
        while err >= num and j < 300:
            print("Round",j)
            g,h = f_funct(newX,w,z, dt)
            if wordy:
                print("g:", np.size(g), "\n h:", np.size(h), "Qsize is:", np.size(Q), "Rsize is:", np.size(R))
            obj = Rho(g,h,Q,R)
            if wordy:
                print("obj", obj)
            d = DMP(newX,w,z,Qinv,Rinv,dt,dim, wordy, f_funct = f_funct, nf_funct = nf_funct)
            if wordy:
                print("shape of d is:", np.shape(d))
                print("shape of X is:", np.shape(newX))
            newX, tinfo = LS(newX,d,w,z,Qinv,Rinv, dt, wordy,f_funct = f_funct, nf_funct = nf_funct)
            err = nla.norm(newX - X)/nla.norm(X)
            traceInfo.append(tinfo)
            Xsaved.append(newX)
            j = j+1
        #save X and plot---------------------------------------\\\\||||---------------
    return newX, Xsaved, traceInfo

def Mat2List(B,n):
    A = [np.zeros((n,n))]
    C = []
    l = len(B)
    l = int(l/n)
    for i in range(l):
        k = 2*i
        C.append(B[k:k+n, k:k+n])
        if i == 0 :
            pass
        else:
            j = n*(i-1)
            A.append(B[k:k+n, j:j+n])
    return C,A

def plotter(gTruth, Ksoln, time,tlt, noisy = False, dotted = True):
    diff = gTruth - Ksoln
    plt.figure(9)
    plt.clf()
    plt.plot(time,gTruth, 'c')
    if dotted:
        plt.scatter(time,Ksoln)
    else:
        plt.plot(time,Ksoln)
    plt.legend(["groundTruth","Kalman"])
    err = nla.norm(diff)/nla.norm(gTruth)
    t = "RelErr = " + str(err)
    if noisy:
        print("Relative Error: "+ str(err))
    plt.title(t)
    plt.savefig(tlt)
    if noisy:
        print ("Image saved as: ", tlt)
    plt.close()

def fulltest(init,dt,N, data_gen,title, rate, Nrate = 0,epochs=5, dim=2,hdim = 1, ending = "", Q = np.zeros(2), 
             R = np.zeros(2),  QR = True, wordy=False, eff=False, DMP = DirectionMinProb, LS = LineSearch, f_funct = F, nf_funct = NablaF):
    X,z,w,time = data_gen(init,dt,N, rate, Nrate)
    if QR:
        Q,R = QRGen(Nrate, rate, N*dim,N*hdim)
    titlefull = title + "Kalman-" + str(N) + ending + ".png" 
    leg = [ "X" , "dX" ]
    if dim > 2:
        leg.append("ddX")
        if dim >3:
            print("Note: Only first 3 dimensions will be plotted.")
    for i in range(hdim):
        label ="obs-"+str(i)
        leg.append(label)
    plt.figure()
    plt.clf()
    x = X[dim-1::dim]
    dx = X[dim-2::dim]
    plt.plot(time,x)
    plt.plot(time, dx)
    if dim > 2:
        ddx = X[dim-3::dim]
        plt.plot(time,ddx)
    if hdim > 1:
        for j in range(hdim):
            obs = z[j::hdim]
            plt.scatter(time,obs)
    else: 
        plt.scatter(time,z)
    plt.legend(leg)
    plt.savefig(titlefull)
    plt.close()

    print("Kalman Smoother running...")

    soln, Xsaved, traceInfo = update(X,w,z,Q,R,dt, num=epochs, dim=dim, wordy=wordy, eff=eff, DMP = DMP , LS = LS, f_funct = f_funct, nf_funct = nf_funct)
    
    
    titleX = title + "Kalman-" + str(N) + "X" + ending + ".png"
    titledX = title + "Kalman-" + str(N) + "dX" + ending + ".png"
    if dim ==2:
        plotter(Xsaved[0][::dim], soln[::dim], time, titledX, noisy = True)
        plotter(Xsaved[0][1::dim], soln[1::dim], time, titleX, noisy = True)
    else: 
        titleddX =  title + "Kalman-" + str(N) +"ddX" + ending + ".png"
        plotter(Xsaved[0][::dim], soln[::dim],time, titleddX, noisy = True)
        plotter(Xsaved[0][1::dim], soln[1::dim], time, titledX, noisy = True)
        plotter(Xsaved[0][2::dim], soln[2::dim], time, titleX, noisy = True)
    print("Test completed.")
    return Xsaved, traceInfo

def datatest(init, dt, N, rate, Nrate):
    T = dt * N    
    time = np.linspace(0,T,N)
    X = np.zeros(2*N)
    X[::2] = np.sin(time)
    X[1::2] = np.cos(time)
    w = np.zeros_like(X)
    w[0:2] = X[0:2]
    z = np.cos(time) + np.random.normal(0,rate, N)
    return X, z,w, time


## Usable class to run experiments and trial with. Similar functionality to other smoothers found
class OptKalmanSmoother:
    def __init__(self,f_function, f_derivative, q_noise, r_noise, initial_point):
        self.f_funct = f_function
        self.f_deriv = f_derivative
        self.q = q_noise
        self.r = r_noise
        self.initPt = initial_point
    
    def smooth(self,z, X, dt, N ,n = 10, obs = 2):
        Q = self.q * np.eye(3*N)
        R = self.r * np.eye(obs*N)
        W = np.zeros_like(X)
        W[0:3] = self.initPt
        z[0:2] = self.initPt[1:3]
        return update(X,W,z,Q,R,dt, dim = 3,num = n, f_funct = self.f_funct, nf_funct = self.f_deriv)
    
    def smoothQ(self,z,X,dt,N,n=10, q = np.eye(3), Qinit = False, obs = 2):
        Q = np.kron(np.eye(N, dtype=int), q)
        if Qinit:
            Q[0:3, 0:3] = np.eye(3)
        R = self.r * np.eye(obs*N)
        W = np.zeros_like(X)
        W[0:3] = self.initPt
        z[0:2] = self.initPt[1:3] 
        return update(X,W,z,Q,R,dt, dim = 3,num = n, f_funct = self.f_funct, nf_funct = self.f_deriv, wordy = False)
    
    def smoothQR(self,z,X,dt,N,n=10, q = np.eye(3), R = np.eye(3), Qinit = False, obs = 2):
        Q = np.kron(np.eye(N, dtype=int), q)
        if Qinit:
            Q[0:3, 0:3] = np.eye(3)
        if len(R) < N:
            R = self.r * np.eye(obs*N)
        W = np.zeros_like(X)
        W[0:3] = self.initPt
        z[0:2] = self.initPt[1:3] 
        return update(X,W,z,Q,R,dt, dim = 3,num = n, f_funct = self.f_funct, nf_funct = self.f_deriv)
    
    def smoothLIN(self,z,X,dt,N,n=10, q = np.eye(3), R = np.eye(3), Qinit = False, obs = 2): 
        W = np.zeros_like(X) 
        W[0:3] = X[0:3]
        Qinv = np.linalg.inv(np.kron(np.eye(N, dtype=int), q))
        Rinv = np.linalg.inv(self.r * np.eye(obs*N))
        G, H = self.f_deriv(X,dt)
        LHS = (np.matmul(np.matmul(np.transpose(G),Qinv),G) + np.matmul(np.matmul(np.transpose(H),Rinv),H)) 
        RHS = (np.matmul(np.matmul(np.transpose(G),Qinv),W)  + np.matmul(np.matmul(np.transpose(H),Rinv),z))
        return np.linalg.solve(LHS,RHS)

class ExtKalmanSmoother:
    def __init__(self,g_mat, h_mat, q_noise, r_noise, initial_point):
        self.g = g_mat
        self.h = h_mat
        self.q = q_noise
        self.r = r_noise
        self.initPt = initial_point

    def smooth(self,z,X,N,q = np.eye(3), Qinit = False, obs = 2):
        Qinv = np.kron(np.eye(N, dtype=int), np.linalg.inv(q))
        if Qinit:
            Qinv[0:3, 0:3] = np.eye(3)
        Rinv = (1/self.r) * np.eye(obs*N)
        W = np.zeros_like(X)
        W[0:3] = self.initPt
        G = np.eye(3*N)
        H = np.empty((2*N,3*N))
        for i in range(N):
            if i < ((N-2)):
                G[3*(i+1):3*(i+2),3*i:3*(i+1)] = -1*self.g
            H[2*i: 2*(i+1), 3*i: 3*(i+1)] = self.h
        GT = G.transpose()
        HT = H.transpose()
        LHS = (GT@Qinv@G + HT@Rinv@H)
        RHS = GT@Qinv@W + HT@Rinv@z
        try:
            x = np.linalg.solve(LHS,RHS)
        except:
            print("Not invertible...Least squares solution returned")
            x = np.linalg.lstsq(LHS,RHS)[0]
        return x

##LookAhead Error for different formulations of G
def lookaheadErr(Xpred, Z, Hmat, Gmat, k = 1, dim = 3, obsdim = 2): 
    gk = np.linalg.matrix_power(Gmat,k)
    error = 0
    Xpred = Xpred.flatten()
    num = len(Xpred)//dim 
    for i in range(num-(k+1)):
        x = Xpred[dim*i: (dim*(i+1))]
        z = Z[obsdim*(i+k): obsdim*(i+k+1)]
        error+= np.linalg.norm((z - (Hmat @ (gk@x))), 2)
    return error/(num-k)

def lookaheadErrUniqueG(Xpred, Z, Hmat, Gmats, dim = 3, obsdim = 2): 
                        #Gmats should be list of matrices in order | 1->2, 2->3, ... , N-1->N for N state measurements
    num = len(Xpred)//dim
    error = 0
    for i in range(num-(2)):
        #print(i, "of", num, "-k+1")
        x = Xpred[dim*i: (dim*(i+1))]
        z = Z[obsdim*(i+1): obsdim*(i+2)]
        #print("z = ", z)
        error+= np.linalg.norm((z - (Hmat @ (Gmats[i]@x))), 2)

    return error/(num-1)

def lookaheadErrFunct(Xpred, Z, Hmat, Gfunct, dim = 3, obsdim = 2):
    k=1 # Because of implementing G as a function of x similarly to the smoothers!
    error = 0
    GBig = Gfunct(Xpred)
    Xpred = Xpred.flatten()
    num = len(Xpred)//dim 
    for i in range(num-(k+1)):
        # print(i, "of", num-k-1)
        x = Xpred[dim*i: (dim*(i+1))]
        gf = GBig[dim*i:dim*(i+1), dim*i:dim*(i+1)]
        z = Z[obsdim*(i+k): obsdim*(i+k+1)]
        # print("z = ", z)
        # print("x = ", x)
        # if i%10 == 0:
        #     print(gf)
        #print("Z shape = ", np.shape(z), "\n Hmat shape = ", np.shape(Hmat), "\n GMats shape = ", np.shape(gk), "\n x shape = ", np.shape(x) )
        error+= np.linalg.norm((z - (Hmat @ gf@ x)), 2)
    #print(error, "\n num = ",num)
    return error/(num-k)


