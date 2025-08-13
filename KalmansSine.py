
import numpy as np
import matplotlib.pyplot as plt
from KalmanCore import NoiseType #Access dictionary of noise levels for given test
from DataReader import CompleteRun as CR


def genData(N, obsrate = 0.35, Genrate = 0):
    T = 2*np.pi
    time = np.linspace(0,T,N)
    DY = np.sin(time) # X
    DX = np.cos(time) # dX
    DZ = -np.sin(time) # ddX
    z=  np.zeros(2*DX.shape[0], dtype=DX.dtype)
    gaussian_noise = np.random.normal(0, (obsrate**2), 2*N)
    z[::2] = DX 
    z[1::2] = DY
    z  = z + gaussian_noise
    X = np.zeros(3*DX.shape[0], dtype=DX.dtype)
    X[::3] = DZ
    X[1::3] = DX
    X[2::3] = DY
    w = np.zeros_like(X)
    w[0:3] = X[0:3]
    return X,z,w, time, DY,DX,DZ, gaussian_noise

RandSeed = 98
np.random.seed(RandSeed) 

obsrate = NoiseType('xlg', 'LIN') # # levels = ['lg', 'xlg', 'sm', 'med'] 
Genrate = 0.05
tag = "-LIN-XLg" 
N = 75 #75 
numb = N
T = 2*np.pi
dt = T/N
epochs = 6
init = np.array([1,0])
Params = np.array([[obsrate,Genrate,N,dt], [0,1,0,epochs]])

X,Z,w, time, groundT_X, groundT_dX, groundT_ddX, noisiness = genData(N, obsrate = obsrate, Genrate = Genrate)
z = Z.reshape(N,2)
optf = False

gT= np.empty(3*N)
gT[::3] = groundT_ddX
gT[1::3] = groundT_dX
gT[2::3] = groundT_X

TRANS = np.array([[1,0,0],[dt,1,0],[0,dt,1]])
OBS = np.array([[0,1,0],[0,0,1]])
Q3d = np.array([[dt, (dt**2)/2, (dt**3)/6],[(dt**2)/2, (dt**3)/3, (dt**4)/8],[(dt**3)/6,(dt**4)/8, (dt**5)/20]])
QFlip = (1/Genrate**2) *np.array([[(dt**5)/20,(dt**4)/8 , (dt**3)/6],[(dt**4)/8, (dt**3)/3,(dt**2)/2 ],[(dt**3)/6,(dt**2)/2,dt ]]) 
R = np.eye(2)
initial_Pt = np.array([[0],[1],[0]])

opt, unsc, ext = True, True, True # If you only want to run experiments on one smoother
saveData, showNoise = False, False #Save all run data to be able to reference later | show scatterplots of noise
genlist =   np.linspace(1.5,15,27)
obslist= np.linspace(0.1,5,21) 


NoiseObs = noisiness #(obsrate)*np.random.randn(2*N,)
NoiseGen = (Genrate**2)*np.random.randn(3*N)
NoiseObsD = (obsrate**2)*np.random.randn(2*N,)
NoiseGenD = (Genrate**2)*np.random.randn(3*N)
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
Noises = np.block([[np.reshape(NoiseObs, (numb,2)), np.reshape(NoiseGen, (numb,3))], 
                   [np.reshape(NoiseObsD, (numb,2)), np.reshape(NoiseGenD, (numb,3))] ])

#Unscented Functs
#transition_functions,      g
def g3n(Y,nse):
    xddot, xdot,x = Y
    x = x + xdot* (dt)
    xdot = xdot + xddot * (dt)
    # xddot = xddot - xdot*(dt)
    return np.array([xddot,xdot,x]) + nse

# observation_functions,    h
def h3n(x,nse):
    __,x2,x3 = x
    return np.array([x2,x3]) + nse

Q03 = Q3d
initial_Pt = [0,1,0] #Same values but different shape required by smoother architecture

#Opt & Ext Functions (Equivalent for linear case)
def g_3(X,dt):
    newX = np.zeros_like(X)
    newX[0:3] = X[0:3]
    A = TRANS
    #NL = k2* np.power(X[2::3],2) + k3 * np.power(X[2::3],3)
    num = X.shape[0]
    for j in range(0,num-3,3):
        i = j+3
        x_prev = X[j:j+3]
        x_now = X[i:i+3]
        newX[i:i+3] = x_now - A@x_prev
    return newX #+ NoiseGen

def gd_3(X,dt):
    A = TRANS
    l = X.shape[0]
    deriv = np.eye(l)
    for i in range(0,l-3,3):
        deriv[i+3:i+6,i:i+3] = -A
        # if i >0:
        #     deriv[i:i+3, i-3:i] = -np.eye(3)
        #deriv[i,i+2] = deriv[i,i+2] + NL[i+2]
    return deriv #+ NoiseGenD

def h_3(X):
    xdots = X[1::3]
    xs = X[2::3]
    obs = np.zeros(xdots.shape[0] + xs.shape[0], dtype=xs.dtype)
    obs[::2] = xdots.flatten()
    obs[1::2] = xs.flatten()
    return obs #+ NoiseObs

def hd_3(X,dim =3):
    mat = np.array([[0,1,0],[0,0,1]])
    l = X.shape[0]//3
    deriv = np.zeros((2*l,3*l))
    for k in range(l):
        i = 2*k
        j = 3*k
        #ns1,ns2 = NoiseObsD[i:i+2]
        deriv[i:i+2, j:j+dim] = mat #+ np.array([[0,ns1,0],[0,0,ns2]])
    return deriv #+ NoiseObsD

def F_3(X,w,z,dt):
    gx = g_3(X,dt) - w
    hx = h_3(X) - z

    return gx,hx

def NF_3(X,dt):
    return gd_3(X,dt), hd_3(X)

#Running the smoother for given parameters sets.
plt.figure(1)
plt.clf()
plt.plot(time,groundT_X)
plt.plot(time,groundT_dX)
plt.plot(time,groundT_ddX)
plt.scatter(time,Z[1::2])
plt.scatter(time,Z[::2])
plt.title("Close to Run")
plt.show()

CR(obslist,genlist, gT, initial_Pt, time, X+NoiseGen, Z, 
   Q3d, np.eye(2), OBS, TRANS, tag, obsrate, Genrate, 
   FExt = F_3, dFExt =  NF_3, FOpt = F_3, dFOpt = NF_3, gUnsc= g3n, hUnsc = h3n, 
   epochs = epochs, savedParams = Params, RDSeed= RandSeed, GenLog = False, Noises = Noises)

