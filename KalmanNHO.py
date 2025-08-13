## Need to finalize Ext Test & then integrate here to run full scale test on all 3 together.
#add all decisions to log file

import numpy as np
import matplotlib.pyplot as plt
from KalmanCore import NoiseType #Access dictionary of noise levels for given test
from DataReader import CompleteRun as CR
from DataReader import Plotter_No_obs as REPlot

level = 'med' ##Available Levels = [ 'lg', 'xlg', 'sm', 'med']
tag =  "-NewOPT3" #all saved filed will have this as ending string
saveData, showNoise, NoObs = True, False, True 
    # Save Data to be used later | show plot of noise | Create plots without observations
qInit = True #Make initial Q_0 = P = I_3

#Generating Parameter Lists
start, stop, GenLog = 0,10, True # start and stop for log, indicator that log scale should be used for generation paramaters
genparam_list = np.logspace(start,stop,16) # Scale is best seen using log scale
obsparam_list= np.linspace(0.1,1.2,15)  


if genparam_list[0] ==0:
    genparam_list[0] = (1/2)*genparam_list[1]
if obsparam_list[0] == 0:
    obsparam_list[0] = (1/2)*obsparam_list[1]
NumTests = len(genparam_list)
ObsTests = len(obsparam_list)

#Setting initial conditions and other parameters
RandSeed = 90 # 90 | 19
np.random.seed(RandSeed)
init = [0.2,0.1] #[dX, X]
N = 100
n = 2
dt = 0.03 #Note: this will be multiplied by n in shear_Data
Genrate = 0.01  
obsrate = NoiseType(level, "NHO")  
epochs = 5
numb= N//n 

omega = 5 
beta = 1.5  #1.5 or 0.2
k2 = 90    #90  or 15
k3 = -0.5

def deriv(x,dx, nse=0): #nse - noise if desired
    temp = omega**2 * x + beta * dx
    soln = k2*(x**2) + k3*(x**3) - temp 
    return soln + nse

Params = np.array([[omega, beta, k2, k3],[dt,numb,init[1], init[0]],[deriv(init[0], init[1]), Genrate,obsrate,epochs]]) 

def gen_data(init, dt,N, Genrate = 0, obsrate=0):
    xdot, x = init
    g = np.random.normal(0,np.sqrt(Genrate))
    xddot = deriv(x,xdot,g)
    tf  = N * dt 
    time = np.linspace(0,tf,N)
    X = np.zeros(3*N)
    X[0] = xddot
    X[1] = xdot
    X[2] = x
    for k in range(1,N):
        j = k*3
        g = np.random.normal(0,Genrate)
        X[j+1] = xdot + xddot* dt
        X[j+2] = x+ xdot*dt
        X[j] = deriv(X[j+2],X[j+1],g)
        xddot,xdot,x = X[j:j+3]
    obs = np.zeros(2*N) 
    noisy = np.random.normal(0,obsrate,2*N)
    obs[::2] = X[1::3]  + noisy[::2]
    obs[1::2] = X[2::3] + noisy[1::2]
    w = np.zeros(3*N)
    w[0:3] = X[0:3]
    return X,obs,w,time , noisy

def shear_Data(Xf,Zf,Wf,timeF,noisy, n = 2, dt=1):
    X = np.zeros(Xf.shape[0]//n)
    X[::3] = Xf[::3*n]
    X[1::3] = Xf[1::3*n]
    X[2::3] = Xf[2::3*n]
   
    W = np.zeros(Wf.shape[0]//n)
    W[0:3] = Wf[0:3]
                        
    Z = np.zeros(Zf.shape[0]//n)
    Z[::2] = Zf[::2*n]
    Z[1::2] = Zf[1::2*n]
    
    noisyNew = np.zeros(noisy.shape[0]//n)
    noisyNew[::2] = noisy[::2*n]
    noisyNew[1::2] = noisy[1::2*n]

    time = timeF[::n]
    newDT = dt* n
    return X,Z,W,time, newDT, noisyNew

Xfull, obsfull, wfull, timefull, noisyFull = gen_data(init, dt, N, Genrate, obsrate)
X,Z,W,time, dt, noisiness = shear_Data(Xfull, obsfull, wfull, timefull,noisyFull, n, dt = dt)
z = Z.reshape(N//n,2)
groundT_X = X[2::3]
groundT_dX = X[1::3]
groundT_ddX = X[::3]
groundTruth = X

NoiseObs = noisiness 
NoiseGen = (Genrate)*np.random.randn(3*numb)
NoiseObsD = (obsrate)*np.random.randn(2*numb,)
NoiseGenD = (Genrate)*np.random.randn(3*numb)
Noises = np.block([[np.reshape(NoiseObs, (numb,2)), np.reshape(NoiseGen, (numb,3))], 
                   [np.reshape(NoiseObsD, (numb,2)), np.reshape(NoiseGenD, (numb,3))] ])

if showNoise:
    plt.figure(2)
    plt.clf()
    plt.scatter(time, NoiseObs[::2], label = 'Observation noise1')
    plt.scatter(time, NoiseObs[1::2], label = 'Observation noise2')
    plt.scatter(time, NoiseObsD[::2], label = "ObsD Noise1")
    plt.scatter(time, NoiseObsD[1::2], label = "ObsD Noise1")
    plt.legend()
    plt.figure(5)
    plt.clf()
    plt.scatter(time, NoiseGen[::3], label = 'Generation noise1')
    plt.scatter(time, NoiseGen[1::3], label = 'Generation  noise2')
    plt.scatter(time, NoiseGen[2::3], label = 'Generation  noise3')
    plt.scatter(time, NoiseGenD[::3], label = "Generation D Noise1")
    plt.scatter(time, NoiseGenD[1::3], label = "Generation D Noise2")
    plt.scatter(time, NoiseGenD[2::3], label = "Generation D Noise3")
    plt.legend()
    plt.show()

Qtemp = np.array([[dt, (dt**2)/2, (dt**3)/6],[(dt**2)/2, (dt**3)/3, (dt**4)/8],[(dt**3)/6,(dt**4)/8, (dt**5)/20]])
Q3d = Qtemp         
print("Q matrix = ", Q3d)
Qmin = np.min(Q3d)
print("minimal entry in Q matrix is: ",Qmin, "\n genparam_list = ", genparam_list)
initial_Pt = np.array([deriv(init[1],init[0]), init[0], init[1]])

#transition_functions,      g
def g3n(Y,nse):
    xddot, xdot,x = Y
    x = x + xdot* (dt) #changed shear function to automatically update dt 
    xdot = xdot + xddot * (dt)
    xddot = (omega**2 * x + beta * xdot)*(-dt) + nse[0]
            #deriv(x,xdot)*dt
    return np.array([xddot,xdot,x])
# observation_functions,    h
def h3n(x,nse):
    __,x2,x3 = x
    return np.array([x2,x3]) + nse

#OPT and EXT Functions
def g_3(X,dt, nl=1, noise = 0):
    newX = np.zeros_like(X)
    newX[0:3] = X[0:3]
    A = np.array([[1,-beta*dt, -dt*(omega**2)],[dt,1,0],[0,dt,1]])
    NL = k2* np.power(X[2::3],2) + k3 * np.power(X[2::3],3)
    num = X.shape[0]
    for j in range(3,num-3,3):
       # i = j+3
        pastX = X[j-3:j] # corrected g function- I think! Test 2 & kept 4
        x3 = X[j:j+3]
        newX[j:j+3] = A@pastX 
        newX[j] = newX[j] + nl* NL[j//3]
        newX[j:j+3] = x3- newX[j:j+3]
    return newX #+ (noise*(Genrate)*np.random.randn(3*numb)) #NoiseGen)

def g_Ext(X,dt):
    return g_3(X,dt,nl=0)

def gd_Ext(X,dt):
    return gd_3(X,dt,nl=0)

def gd_3(X,dt, nl=1):
    A = np.array([[1,-beta*dt, -dt*(omega**2)],[dt,1,0],[0,dt,1]])
    NL = 2* np.ones_like(X) + 3* X #np.power(X,2)
    l = X.shape[0]
    deriv = np.eye(l)
    for i in range(0,l-3,3):
        Mat = A + nl* np.array([[0,0,NL[i+2]],[0,0,0],[0,0,0]])
        deriv[i+3:i+6,i:i+3] = -Mat 
        #deriv[i,i+2] = deriv[i,i+2] + NL[i+2]
    return deriv 

def h_3(X, noise = 1):
    xdots = X[1::3]
    xs = X[2::3]
    obs = np.zeros(xdots.shape[0] + xs.shape[0], dtype=xs.dtype)
    obs[::2] = xdots.flatten()
    obs[1::2] = xs.flatten()
    return obs +(noise*obsrate*np.random.randn(2*numb))# NoiseObs) # Note when noise is removed OPT becomes worse

def hd_3(X,dim =3):
    mat = np.array([[0,1,0],[0,0,1]])
    l = X.shape[0]//dim
    deriv = np.zeros((2*l,3*l))
    for k in range(l):
        i = 2*k
        j = 3*k
        deriv[i:i+2, j:j+dim] = mat
    return deriv 

#Combine g & h functions together for functionality with OKS class
def F_3(X,w,z,dt):
    gx = g_3(X,dt) - w
    hx = h_3(X) - z

    return gx,hx

def NF_3(X,dt):
    return gd_3(X,dt), hd_3(X)

def F3Ext(X,w,z,dt):
    gx = g_Ext(X,dt)
    hx = h_3(X)
    return gx,hx

def NFExt(X,dt):
    g = gd_Ext(X,dt)
    h = hd_3(X)
    return g,h

#Some Matrix Formulations
Hmat = np.array([[0,1,0],[0,0,1]])
def GMat(X): #For LAE
    A = np.array([[1,-beta*dt, -dt*(omega**2)],[dt,1,0],[0,dt,1]])
    NL = 2* np.ones_like(X) + 3* X #np.power(X,2) 
    l = len(X)
    if l ==3:
        return A+np.array([[0,0,NL[2]],[0,0,0],[0,0,0]])
    Gmat = np.eye(l-3) 
    for i in range(0,l-3,3):
        Gmat[i:i+3, i:i+3] = A+np.array([[0,0,NL[i+2]],[0,0,0],[0,0,0]])
    return Gmat

plt.figure(0)
plt.clf()
plt.plot(time, groundT_X)
plt.scatter(time,Z[1::2])
plt.scatter(time,Z[::2])
plt.plot(time, groundT_dX)
plt.legend(["X", "X Obs", "dX", "dX Obs"])
plt.title('Close to start Run')
plt.show()

CR(obsparam_list, genparam_list, groundTruth, initial_Pt, time, X+NoiseGen, Z, 
   Q3d, np.eye(2), Hmat, GMat, tag, obsrate, Genrate, 
   FExt = F3Ext, dFExt =  NFExt, FOpt = F_3, dFOpt = NF_3, gUnsc= g3n, hUnsc = h3n, 
   epochs = epochs, savedParams = Params, RDSeed= RandSeed, GenLog = GenLog, Noises = Noises, 
   LAEfun = True, SMLin = False)


if NoObs: #Produce plots without Observations
   REPlot(tag)

