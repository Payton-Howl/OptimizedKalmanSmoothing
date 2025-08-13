#Reading the data from the .npz file froma  trial for a specific smoother
## File is organized into several matrices, runs, errs, params, mats

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 
from KalmanCore import OptKalmanSmoother
from KalmanCore import lookaheadErrFunct as LAEF
from KalmanCore import lookaheadErr as LAE
from pykalman import UnscentedKalmanFilter 
import time as tic


tag = "-NHOtest"
Fdata = False
plane = False
printer = False
loading = False
 
 #File 1
if loading:
    filename = "FData\FullData-OPT"+tag+".npz" if Fdata else "FullData-OPT"+tag+".npz" 
    smoother = "OPT"

    Data = np.load(filename)
    Trials = Data['runs']
    Errors = Data['errs']
    Parameters = Data['params'].flatten()
    TrialParams= Data['test']
    Noises = Data['noise']

    BestIdx = Parameters[-4:]
    #GRNDTruth = Trials[int(BestIdx[3])]

if printer:
    text = "Parameters for " + filename + "\n"

    params_names = ["Omega = ", "Beta = ", "K2 = ", "K3 = ",
                "dt = ", "N = ", "initial X = ", "inital dX = ",
                "inital ddX = ", "Gen Noise = ", "Obs Noise = ","epochs = "]
    for i in range(12):#len(Parameters)):
        text += params_names[i] + str(Parameters[i]) + '\n'
        
    print("shape of runs = ", np.shape(Trials))
    print(text)
# File 2
if loading:
    filename2 = "FData\FullData-EXT"+tag+".npz"  if Fdata else "FullData-EXT"+tag+".npz" 
    smoother2 = "EXT"
    #filenameGT = "FullData-UNSCquickgtruth.npz"
    DataE = np.load(filename2)
    TrialsEXT = DataE['runs']
    ErrorsEXT = DataE['errs']
    ParametersEXT = DataE['params'].flatten()
    #MatricesEXT = DataE['mats']
    TrialParamsEXT= DataE['test']
    BestIdx2 = ParametersEXT[-4:]

if printer:
    text = "Parameters for " + filename2 + "\n"
    params_names = ["Omega = ", "Beta = ", "K2 = ", "K3 = ",
                "dt = ", "N = ", "initial X = ", "inital dX = ",
                "inital ddX = ", "Gen Noise = ", "Obs Noise = ","epochs = "]
    for i in range(12):
            text += params_names[i] + str(Parameters[i]) + '\n'
    print("shape of runs = ", np.shape(TrialsEXT)) 
    print(text)
# File 3
if loading:
    filename3 = "FData\FullData-UNSC"+tag+".npz"  if Fdata else "FullData-UNSC"+tag+".npz" 
    smoother3 = "UNSC"
    DataU = np.load(filename3)
    TrialsU = DataU['runs']
    ErrorsU = DataU['errs']
    ParametersU = DataU['params'].flatten()
    #MatricesU = DataU['mats']
    TrialParamsU= DataU['test']
    truth = DataU['truth']
    BestIdx3 = ParametersU[-4:]
    ErrsLAE = ErrorsU[3, :,:]

if printer:
    text = "Parameters for " + filename3 + "\n"

    params_names = ["Omega = ", "Beta = ", "K2 = ", "K3 = ",
                "dt = ", "N = ", "initial X = ", "inital dX = ",
                "inital ddX = ", "Gen Noise = ", "Obs Noise = ","epochs = "]
    for i in range(12):
            text += params_names[i] + str(Parameters[i]) + '\n'
    print("shape of trials = ", np.shape(TrialsU))  
    
    print(text)
    

## --------------------------|| LAE Comparison || ------------------------##

def LAEComp(NHO = True, show = False, GRNDTruth = None):
    if NHO: 
        omega = Parameters[0] # 5| Big10
        beta = Parameters[1]  #1.5 or 0.2
        k2 = Parameters[2]    #90  or 15
        k3 = Parameters[3] #-0.5
        dt = Parameters[4]
        time = np.linspace(0,3,50)
        Gmat = np.array([[1,-beta*dt, -dt*(omega**2)],[dt,1,0],[0,dt,1]])
        N = 50 #Check
        noisiness = Noises[0: 2*N]
        ObsX = GRNDTruth[2::3] + noisiness[1::2]
        ObsXdot = GRNDTruth[1::3] + noisiness[::2]
        Obs = np.empty_like(noisiness)
        Obs[::2] = ObsXdot
        Obs[1::2] = ObsX

    else:
        dt = Parameters[2] # Check this for sine
        Gmat = np.array([[1,0,0],[dt,1,0],[0,dt,1]])
        time = np.linspace(0, 2*np.pi, 75)
        noisiness = Noises[0: 150]
        Obs = np.empty_like(noisiness)
        Obs[1::2] = np.sin(time) 
        Obs[::2] = np.cos(time)
        Obs = Obs+noisiness
        #print("ObsX shape", ObsX.flatten().shape)
        plt.figure(0)
        plt.scatter(time,Obs[1::2], label = "ObsX")
        plt.scatter(time, Obs[::2], label = "Obs Xdot")
        plt.legend()
        plt.show()

    Tester = TrialParams
    NumTests, ObsTests = np.shape(Tester[0])
    print(NumTests,"= Nums Test\nObs Tests = ", ObsTests)

    #Plotting error plots (l2 and LAE)
    ErrUnsc = np.empty((NumTests, ObsTests))
    ErrOpt = np.empty_like(ErrUnsc)
    ErrEopt = np.empty_like(ErrUnsc)
    Hmat = np.array([[0., 1., 0.], [0., 0., 1.]])  


    for i in range(NumTests):
        #print("i =", i)
        for j in range(ObsTests):
            #print("j = ",j)
            #print((i*ObsTests)+j)
                    
            estOpt = Trials[(i*ObsTests)+j]                                     # OptX   = estOpt[2::3]   # OptXdot  = estOpt[1::3]# OptXddot = estOpt[::3]
            ErrOpt[i,j] = LAE(estOpt, Obs, Hmat, Gmat)
        # ErrOpt[2,i,j] =LAE(OptXddot, ObsXddot, Hmat, Gmat)
            
            estEOpt = TrialsEXT[(i*ObsTests)+j]
            
            if tag == "00test" :
                EOptX   = estEOpt[:,2]#
                EOptXdot  = estEOpt[:,1]#
                EOptXddot = estEOpt[:,0]#
            else:
                EOptX   = estEOpt[2::3]   # [:,2]#
                EOptXdot  = estEOpt[1::3] # [:,1]#
                EOptXddot = estEOpt[::3] # [:,0]#
            estE2 = np.empty_like(estOpt)
            estE2[::3] = EOptXddot.flatten()
            estE2[1::3] = EOptXdot.flatten()
            estE2[2::3] = EOptX.flatten()

            ErrEopt[i,j] = LAE(estE2, Obs, Hmat, Gmat)
            est3D = TrialsU[(i*ObsTests)+j]
            unscentedX   = est3D[:,2]
            unscentedXdot  = est3D[:,1]
            unscentedXddot = est3D[:,0]
            estUNSC = np.empty_like(estOpt)
            estUNSC[::3] = unscentedXddot
            estUNSC[1::3] = unscentedXdot
            estUNSC[2::3] = unscentedX
            ErrUnsc[i,j] = LAE(estUNSC, Obs, Hmat, Gmat)


    plt.figure(2)
    plt.contourf(TrialParams[0], TrialParams[1], ErrUnsc)
    plt.colorbar(shrink = 0.9)
    plt.title("Unscented Errors")
    #plt.savefig("LAE-UNSC"+tag+ ".png")

    plt.figure(5)
    plt.contourf(TrialParams[0], TrialParams[1], ErrEopt)
    plt.colorbar(shrink = 0.9)
    plt.title("EXT Errors")
    #plt.savefig("LAE-EXT"+tag+ ".png")

    plt.figure(7)
    plt.contourf(TrialParams[0], TrialParams[1], ErrOpt)
    plt.colorbar(shrink = 0.9)
    plt.title("OPT Errors")
    #plt.savefig("LAE-OPT"+tag+ ".png")
    if show:
        plt.show()
    plt.clf()
    #plt.close()

    MinU_LAE = np.argmin(ErrUnsc)
    MinE_LAE = np.argmin(ErrEopt)
    MinO_LAE = np.argmin(ErrOpt)


    ending = ["xddot", "xdot","x"]
    titles = ["Second Derivative of X", "Derivative X", "X"]
    for j in range(3):
            plt.figure(j)
            plt.title(titles[j])
            plt.plot(time,Trials[int(MinO_LAE)][j::3], label = "OKS LAE", color = 'b', alpha = 1 ,linestyle = "dashed") 
            plt.plot(time,Trials[int(BestIdx[j])][j::3], label = "OKS", color = 'b', alpha = 0.5 ) #linestyle = "dashed", 
            plt.plot(time,TrialsU[int(MinU_LAE)][:,j], label = "UKS LAE",  color = 'm', alpha = 1, linestyle = 'dashed')
            plt.plot(time,TrialsU[int(BestIdx3[j])][:,j], label = "UKS",  color = 'm', alpha = 0.7) #linestyle = 'dashed',
            plt.plot(time,TrialsEXT[int(MinE_LAE)][j::3], label = "EKS LAE",  color = 'g', alpha = 1, linestyle = "dashed")
            plt.plot(time,TrialsEXT[int(BestIdx2[j])][j::3], label = "EKS",  color = 'g', alpha = 0.5) #, alpha = 0.7), linestyle = "dashdot",
            plt.legend( loc = "lower center", ncol=3) #labels
            plt.savefig("LAEComp-" +ending[j]+tag+".png")
            if show:
                plt.show()
            plt.clf()


    #scatterplot of error code

    plt.figure(10) # TBCompleted
    plt.title("Errors LAE vs L2")
    idx = BestIdx[3]
    #print("errors shape", np.shape(Errors[0,:,:]), "\n index: ",np.unravel_index(int(idx),np.shape(Errors[0,:,:]))) #print("ErrOpt shape", np.shape(ErrOpt)) 
    # need to fix indexing... check ordering of everything
    id1, id2 = np.unravel_index(int(idx),np.shape(Errors[0,:,:])) # OPT L2
    plt.scatter([0,0,0],Errors[:,id1,id2], color = 'k', label = "L2")
    plt.scatter(0, ErrOpt[id2,id1], color = 'm', label = "LAE")
    id1, id2 = np.unravel_index(int(MinO_LAE),np.shape(ErrOpt)) # OPT L2
    plt.scatter([1,1,1], Errors[:, id2,id1], color='k') 
    plt.scatter(1, ErrOpt[id1,id2], color = 'm') 
    plt.legend()
    plt.show()

##____________ Test LAE on a few results _______________________
def LAEtest(IDXs = []):
    dt = 0.03 #* n
    omega = 5 # Big10
    beta = 1.5  #1.5 or 0.2
    start, stop = 20,40 # max 50
    length = stop - start -1

    G = np.array([[1,-beta*dt, -dt*(omega**2)],[dt,1,0],[0,dt,1]])
    H = np.array([[0,1,0],[0,0,1]])
    time = np.linspace(0,Parameters[0],int(Parameters[5]) )
    littleTime = time[start:stop]



    z1 = Noises[(2*start):(2*stop):2] + Trials[78][(3*start)+1:(3*stop):3]    
    z2 = Noises[(2*start +1):(2*stop):2] + Trials[78][(3*start +2):(3*stop):3]
    z = np.empty(2*(stop-start))
    z[::2] = z1
    z[1::2] = z2

    plt.figure(2)
    plt.plot(littleTime,Trials[78][(3*start)+2:(3*stop):3] , label = "smoother output")
    plt.scatter(littleTime, z2, label = "observations", marker = "D", c = 'k' )
    plt.figure(3)
    plt.plot(littleTime,Trials[78][(3*start)+1:(3*stop):3] , label = "smoother output")
    plt.scatter(littleTime, z1, label = "observations", marker = "D", c = 'k' )
    if len(IDXs) <=1:
        IDXs = np.random.randint(0,np.shape(Trials)[0], 5)
    for ind in IDXs:
        print(ind)      #print(np.shape(TrialsU[ind]))
        ind = int(ind)
        xpred1 = TrialsU[ind][start:stop, :].flatten()
        xpred2 = Trials[ind][(3*start):(3*stop)]
        print("UNSC : ",LAE(xpred1,z,H,G,k=1, dim =3, obsdim = 2))
        print("OPT : ", LAE(xpred2,z,H,G,k=1, dim =3, obsdim = 2))
        x1,x2 = [],[]
        x1o,x2o = [],[]
        for i in range(length):
            x1.append(np.array([0,0,1]) @ G @ xpred1[3*i:(3*(i+1))])
            x2.append(np.array([0,1,0]) @ G @ xpred1[3*i:(3*(i+1))])
            x1o.append(np.array([0,0,1]) @ G @ xpred2[3*i:(3*(i+1))])
            x2o.append(np.array([0,1,0]) @ G @ xpred2[3*i:(3*(i+1))])

        plt.figure(2)
        plt.scatter(littleTime[1:], x1, label = str(ind))
        plt.scatter(littleTime[1:], x1o, label = str(ind)+"opt")
        plt.figure(3)
        plt.scatter(littleTime[1:], x2, label = str(ind))
        plt.scatter(littleTime[1:], x2o, label = str(ind) +"opt")


    plt.figure(2)
    plt.legend()

    plt.figure(3)
    plt.legend()

    plt.show()

IdxLabs= [['MIN_OPT_ddx_Errors', 'MIN_OPT_dX_Errors', 'MIN_OPT_X_Errors', 'MIN_Opt_Avg', 'MIN_OPT_LAE'], 
       ['MIN_EXT_ddx_Errors', 'MIN_EXT_dX_Errors', 'MIN_EXT_X_Errors', 'MIN_Ext_Avg', 'MIN_EXT_LAE'],
       ['MIN_UNSC_ddx_Errors', 'MIN_UNSC_dX_Errors', 'MIN_UNSC_X_Errors', 'MIN_Unsc_Avg','MIN_UNSC_LAE']]
PdLabsFull = ["Obs_Parameter", "Gen_Parameter", "NSE_obs", "NSE_gen", "OPT_ddx_Errors",  "OPT_dX_Errors", "OPT_X_Errors", "OPT_LAE",  "EXT_ddx_Errors", "EXT_dX_Errors", "EXT_X_Errors",  "EXT_LAE", "UNSC_ddx_Errors",  "UNSC_dX_Errors", "UNSC_X_Errors", "UNSC_LAE", "ErrInd_0", "ErrInd_1"]
ParamList = ["Obs_Parameter", "Gen_Parameter", "ErrInd_0", "ErrInd_1" ]
PdLabels = ["Obs_Parameter", "Gen_Parameter", "NSE_obs", "NSE_gen"]
Oheads = ["OPT_ddx_Errors",  "OPT_dX_Errors", "OPT_X_Errors", "OPT_LAE"] 
Eheads = ["EXT_ddx_Errors", "EXT_dX_Errors", "EXT_X_Errors",  "EXT_LAE"]
Uheads = ["UNSC_ddx_Errors",  "UNSC_dX_Errors", "UNSC_X_Errors", "UNSC_LAE"]
Heads = dict(o=  Oheads, u=Uheads, e=Eheads)
XErrs = [["OPT_X_Errors",  "EXT_X_Errors",  "UNSC_X_Errors"],['MIN_OPT_X_Errors','MIN_EXT_X_Errors', 'MIN_UNSC_X_Errors']]
dXErrs = [["OPT_dX_Errors", "EXT_dX_Errors" ,"UNSC_dX_Errors"], ['MIN_OPT_dX_Errors','MIN_EXT_dX_Errors', 'MIN_UNSC_dX_Errors']]
ddXErrs =[["OPT_ddx_Errors", "EXT_ddx_Errors", "UNSC_ddx_Errors"  ],['MIN_OPT_ddx_Errors', 'MIN_EXT_ddx_Errors','MIN_UNSC_ddx_Errors']]
LAErrs = [["OPT_LAE", "EXT_LAE", "UNSC_LAE"],['MIN_OPT_LAE','MIN_EXT_LAE','MIN_UNSC_LAE']]
AvgErrs = ['MIN_Opt_Avg','MIN_Ext_Avg', 'MIN_Unsc_Avg']



def MiniDF(Headings, Frame, avg = False, opt=True, ext=True,unsc= True, MakeMins = False): 
#Creates new DataFrame with indices of type of error minimized and full row from big table
#Indices = "MIN_" + Heading  with Columns =  Headings
    length = len(Headings) -6
    if avg: 
        length += (int(opt)+int(ext)+int(unsc))
    Mini = np.zeros((length, len(Headings)))
    for j, Errtype in enumerate(Headings[4:-2]):
        k = np.argmin(Frame.loc[:,Errtype])
        h = np.min(Frame.loc[:, Errtype])
        new_row = [h]
        for element in Frame.iloc[k, :]:
            new_row.append(element)
        Mini[j,:] = new_row[1:]
    new_title = ["MIN_"+ header for header in Headings[4:-2]]
    if avg:
        if opt:
            new_title.append("MIN_Opt_Avg")
            Opt = np.argmin(np.average(Frame.loc[:,Oheads[:-1]], axis = 1))
        else: 
            Opt = None
        if ext:
            new_title.append("MIN_Ext_Avg")
            Ext = np.argmin(np.average(Frame.loc[:,Eheads[:-1]], axis = 1))
        else: 
            Ext = None
        if unsc:
            new_title.append("MIN_Unsc_Avg")
            Unsc = np.argmin(np.average(Frame.loc[:,Uheads[:-1]], axis = 1))
        else:
            Unsc = None

        for h in [Opt,Ext,Unsc]:
                if h == None:
                    pass
                else:
                    j+=1
                    new_row = []
                    for element in Frame.iloc[h, :]:
                        new_row.append(element)
                    Mini[j,:] = new_row
    #print("new titles : ", new_title )
    Mins = pd.DataFrame(Mini, index = new_title, columns = Headings)
    if MakeMins:
        minis = []
        if opt:
            minis.append(CallErrors("o", Mins))
        if ext:
            minis.append(CallErrors("e", Mins))
        if unsc:
            minis.append(CallErrors("u", Mins))
        return Mins, minis
    else:
        return Mins

def CallErrors(smoother, DF, params = True, Headings = ParamList):
#Take parameter columns(if params = true) plus specificed headings of DataFram DF
    headings = Heads[smoother]
    if params:
        heads = Headings[:2]
        endings = Headings[-2:]
    else:
        heads = []
    for h in headings:
        heads.append(h)
    if params:
        for h in endings:
            heads.append(h)
    return DF.loc[:, heads]

def plotSSmoother(DF, Trials, headings, time, p = 1, lab = True, 
                  save = False, title = None, truth = np.zeros(10), obs = np.array([0]), flip = False):
    plt.figure(8) # TBD: Add (gen, Obs) and optional observations scatter plot
    plt.clf()
    plt.plot(time, truth[p::3], label = "GT", linewidth =3, color = 'k')
    if obs[0] != 0:
        plt.scatter(time, obs, label = "Obs")
    tit = ["Second Derivative of X", "First Derivative of X", "X"]
    if flip:
        tit = np.flip(tit)
    for heading in headings:
        id0 = int(DF.loc[heading, "ErrInd_0"])
        id1 = int(DF.loc[heading, "ErrInd_1"])
        gen = str(round(DF.loc[heading, "Gen_Parameter"],2))
        ob = str(round(DF.loc[heading, "Obs_Parameter"],2))
        run = Trials[id0,id1,:]
        words = heading.split("_")
        plt.plot(time, run[p::3], label = words[2] +" (" + gen + " , " + ob+")")
    if lab:
        plt.legend(ncol = 2)
        plt.title(tit[p])
    if save:
        plt.savefig(title + ".png")
    else:
        plt.show()

def ErrorPlotter(obs, gen, Err, tag = "0", smoother = "", logId = False):
    genLab = "Gen Rate Param"
    fig = plt.figure() 
    plt.clf()
    ax = fig.add_subplot(2,2, 1)
    ax.set_ylabel(genLab)
    ax.set_title("Second Derivative Errors")
    surf = ax.contourf( obs,gen, Err[0, :,:]) 
    ax.set_xticks([]) 
    fig.colorbar(surf,ax=ax, shrink = 0.9)
    ax = fig.add_subplot(2,2, 2)
    ax.set_title("First Derivative Errors")
    surf = ax.contourf( obs, gen, Err[1, :,:])
    ax.set_yticks([]) 
    ax.set_xticks([]) 
    fig.colorbar(surf,ax=ax, shrink = 0.9)
    ax = fig.add_subplot(2,2, 3)
    ax.set_title("X Errors")
    ax.set_xlabel("Obs Rate Param")
    if logId:
        ax.set_ylabel("Log-Scaled")
    else:
        ax.set_ylabel(genLab)
    surf = ax.contourf( obs,gen, Err[2, :,:])
    fig.colorbar(surf,ax=ax, shrink = 0.9)
    ax = fig.add_subplot(2,2,4)
    ax.set_xlabel("Obs Rate Param")
    ax.set_title("LookAhead Errors")
    surf = ax.contourf( obs,gen, Err[3, :,:])  
    ax.set_yticks([]) 
    fig.colorbar(surf,ax=ax, shrink = 0.9)
    plt.savefig(smoother+"Errs"+tag+".png")
    #plt.show()

def FullPlot(obsL, genL,  time, Errs, truth, observ, tag, Smoothers, DFS, Trials, flip = False, LogId = False):
    ending = ["xddot", "xdot","x"]
    smooth = ["Opt",  "Extended", "Unscented"] ##opt, ext, unsc = Smoothers
    line = ["dashdot", "dotted", "dashed"]
    if flip:
        ending = np.flip(["xddot", "xdot","x"])
    for i, test in enumerate(Smoothers):
        if test:
            for j in range(3):
                title = "MIN_"+ smooth[i]+"-"+ending[j]+tag
                if flip:
                    if j<=1:
                        plotSSmoother(DFS[i], Trials[i,0], IdxLabs[i],time,  p = j, lab = True, save = True, 
                                title = title, truth = truth, obs = observ[:,j], flip = True)
                    else:
                        plotSSmoother(DFS[i], Trials[i,0], IdxLabs[i],time,  p = j, lab = True, save = True, 
                                title = title, truth = truth, flip = True)
                else:
                    if j>=1:
                        k = np.abs(1-j)
                        plotSSmoother(DFS[i], Trials[i,0], IdxLabs[i],time,  p = j, lab = True, save = True, 
                                title = title, truth = truth, obs = observ[:,k])
                    else:
                        plotSSmoother(DFS[i], Trials[i,0], IdxLabs[i],time,  p = j, lab = True, save = True, 
                                title = title, truth = truth)
            if LogId:
                logGen = np.log10(genL)
                ErrorPlotter(obsL, logGen, Errs[i,0], tag = tag, smoother = smooth[i]+"-Log", logId = True)
                print("Saved Error plot as: "+smooth[i]+"-LogErrs"+tag+".png")
                
            else:
                ErrorPlotter(obsL, genL, Errs[i,0], tag = tag, smoother = smooth[i])
    for j in range(3):
        plt.figure(j*6)
        plt.clf()
        plt.title(ending[j]) #+ " (Gen , Obs)")
        plt.plot(time,truth[j::3], linewidth=3, color='k', label = "Ground Truth" )
        if j >= 1 and not flip:
            k = abs(1-j)
            plt.scatter(time, observ[:,k], label = "Obs" ) 
        elif j<= 1 and flip:
            plt.scatter(time, observ[:,j], label = "Obs")
        for i,test in enumerate(Smoothers):
            k = np.abs(2-j) if flip else j
            id1, id2 = int(DFS[i].loc[IdxLabs[i][k],"ErrInd_0"]), int(DFS[i].loc[IdxLabs[i][k],"ErrInd_1"]) 
            plt.plot(time, Trials[i,0][id1,id2, j::3], label = smooth[i], linestyle = line[i])
        plt.legend( loc = "lower center", ncol=3) 
        plt.savefig("BestComp-"+ending[j]+tag+".png")

def CompleteRun(obs, gen, GroundTruth,initPoint, time, noisyX,Z, Qmat, Rmat, Hmat, Gmat, tag, rate, Nrate,
                    FExt, dFExt, FOpt, dFOpt, gUnsc, hUnsc, flip = False, epochs = 10, savedParams = np.empty(4), 
                    saveData = True, RDSeed = 90, GenLog = False, Noises = np.zeros((2,2)), LAEfun = False, SMLin= True):
    np.random.seed(RDSeed)
    if obs[0] == 0:
        obs = obs[1:]
    if gen[0]==0:
        gen = gen[1:]
    nGen, nObs = len(gen), len(obs)
    N = len(GroundTruth)
    n, dt = N//3, time[10]-time[9]
    z = np.reshape(Z, (n,2))
    groundT_ddX,  groundT_dX, groundT_X = GroundTruth[::3], GroundTruth[1::3],GroundTruth[2::3]
    if flip:
        groundT_X,  groundT_dX, groundT_ddX = GroundTruth[::3], GroundTruth[1::3],GroundTruth[2::3]
    optTESTS =np.empty((nGen, nObs, N))
    ExtTESTS = np.empty_like(optTESTS)
    unscentedTESTS = np.empty_like(optTESTS)
    ErrOpt = np.zeros((4,nGen,nObs))
    ErrExt = np.zeros_like(ErrOpt)
    ErrUnsc = np.zeros_like(ErrOpt)
    PDArray = np.empty(((nGen*nObs), len(PdLabsFull)))
    start = tic.time()
    for i, GEN_PARAM in enumerate(gen):
        print(i) 
        Q3 = Qmat *GEN_PARAM 
        for j,OBS_PARAM in enumerate(obs):
            # print("Testing Obs Rate = ", OBS_PARAM)
            new_row = []
            for term in [OBS_PARAM, GEN_PARAM, rate, Nrate]:
                new_row.append(term)
            # print(new_row)        if opt:
            OKS = OptKalmanSmoother(FOpt, dFOpt, GEN_PARAM,OBS_PARAM,initPoint)  #test 4
            if SMLin:
                estOpt = OKS.smoothLIN(Z,noisyX, dt, n, n = epochs, q = Q3, Qinit=True)
            else:
                estOpt, _,_ = OKS.smoothQ(Z,noisyX, dt, n, n = epochs, q = Q3, Qinit=True) #qInit)
            optTESTS[i,j, :] = estOpt

            OptX   = estOpt[2::3]   
            OptXdot  = estOpt[1::3]
            OptXddot = estOpt[::3]

            ErrOpt[0,i,j] = np.linalg.norm(groundT_ddX-OptXddot)/np.linalg.norm(groundT_ddX)
            ErrOpt[1,i,j] = np.linalg.norm(groundT_dX-OptXdot)/np.linalg.norm(groundT_dX)
            ErrOpt[2,i,j] = np.linalg.norm(groundT_X-OptX)/np.linalg.norm(groundT_X)
            ErrOpt[3,i,j] = LAEF(estOpt, Z, Hmat,Gmat) if LAEfun else LAE(estOpt, Z, Hmat,Gmat) 
            for err in ErrOpt[:, i,j]:
                new_row.append(err)
        
            OEKS = OptKalmanSmoother(FExt, dFExt, GEN_PARAM, OBS_PARAM,initPoint)
            if SMLin:
                estEOpt = OEKS.smoothLIN(Z,noisyX, dt, n, n = 1, q = Q3, Qinit = True)
            else:
                estEOpt, Xsaved, TInfo = OEKS.smoothQ(Z,noisyX, dt, n, n = 1, q = Q3, Qinit = True)
            #print("Returned OPT Output is shape:", np.shape(estOpt)) # !!Print something if singular? (2/12)
            ExtTESTS[i,j,:] = estEOpt
            ExtX   = estEOpt[2::3]   
            ExtXdot  = estEOpt[1::3]
            ExtXddot = estEOpt[::3]

            ErrExt[0,i,j] = np.linalg.norm(groundT_ddX-ExtXddot)/np.linalg.norm(groundT_ddX)
            ErrExt[1,i,j] = np.linalg.norm(groundT_dX-ExtXdot)/np.linalg.norm(groundT_dX)
            ErrExt[2,i,j] = np.linalg.norm(groundT_X-ExtX)/np.linalg.norm(groundT_X)
            ErrExt[3,i,j] = LAEF(estEOpt, Z, Hmat,Gmat) if LAEfun else LAE(estEOpt, Z, Hmat,Gmat)
            for err in ErrExt[:, i,j]:
                new_row.append(err)

            R3 = (OBS_PARAM) * Rmat 

            UKS = UnscentedKalmanFilter(transition_functions = gUnsc, observation_functions = hUnsc, transition_covariance = Q3, 
                                        observation_covariance = R3, initial_state_mean = initPoint, initial_state_covariance= np.eye(3))

            est3D, cov3D = UKS.smooth(z)
            unscentedTESTS[i,j,:] = est3D.flatten()
            unscentedX   = est3D[:,2]
            unscentedXdot  = est3D[:,1]
            unscentedXddot = est3D[:,0]

            ErrUnsc[0,i,j] = np.linalg.norm(groundT_ddX-unscentedXddot)/np.linalg.norm(groundT_ddX)
            ErrUnsc[1,i,j] = np.linalg.norm(groundT_dX-unscentedXdot)/np.linalg.norm(groundT_dX)
            ErrUnsc[2,i,j] = np.linalg.norm(groundT_X-unscentedX)/np.linalg.norm(groundT_X)
            ErrUnsc[3,i,j] = LAEF(est3D.flatten(),Z, Hmat,Gmat) if LAEfun else LAE(est3D.flatten(),Z, Hmat,Gmat)
            for err in ErrUnsc[:, i,j]:
                new_row.append(err)
        
            new_row.append(i)
            new_row.append(j)
            PDArray[(i*nObs)+j, :] = new_row

    elapsed = tic.time() - start
    print("time elapsed to run trials on all 3 smoothers was: ", elapsed)
    Pd_DF = pd.DataFrame(PDArray, columns = PdLabsFull)    
    Pd_DF.to_csv("DF_"+tag+".csv") 
    print("saved DataFrame as:  "+"DF_"+tag+".csv" )
    Mini, DFS =  MiniDF(PdLabsFull, Pd_DF, avg = True, MakeMins=True)  
    print("DataFrame of minimal errors is ... \n", Mini)

    Errs = np.array([[ErrOpt], [ErrExt], [ErrUnsc]])
    Trials = np.array([[optTESTS], [ExtTESTS],[unscentedTESTS]])
    FullPlot(obs,gen, time, Errs, GroundTruth, z, tag, [True,True,True], DFS, Trials, flip = flip, LogId = GenLog)
    print("saved figures with tag :  "+ tag)
    tester = np.meshgrid(gen,obs)
    HR = np.hstack([Hmat, Rmat])
    QG = np.hstack([Qmat, Gmat(np.zeros(3))]) if LAEfun else np.hstack([Qmat, Gmat])
    mats = np.block([[QG], [HR, np.array([[0],[0]])]]) 

    if saveData:
        np.savez("FullData-OPT"+tag+".npz", runs = optTESTS, errs = ErrOpt, params = savedParams, mats = mats, test=tester, noise = Noises)
        np.savez("FullData-UNSC"+tag+".npz", runs = unscentedTESTS, errs = ErrUnsc, params = savedParams, mats = mats, test = tester, noise = Noises, truth = GroundTruth)
        np.savez("FullData-EXT"+tag+".npz", runs = ExtTESTS, errs = ErrExt, params = savedParams, mats = mats, test=tester, noise = Noises)
        print("npz files created/saved with tag :  " +tag)
    else:
        print('Run complete.')

def Plotter_No_obs(tag):
    OPT, EXT, UNSC = np.load("FullData-OPT"+tag+".npz"),np.load("FullData-EXT"+tag+".npz"),  np.load("FullData-UNSC"+tag+".npz" )
    Trials = np.array([[ OPT["runs"]], [EXT["runs"]], [UNSC["runs"]]])
    N = OPT['params'][1,1]
    truth = UNSC['truth']
    df = pd.read_csv( "DF_"+tag+".csv" )
    Pd_DF = df.drop(df.columns[df.columns.str.contains('unnamed', case=False)], axis=1)
    _, DFS =  MiniDF(PdLabsFull, Pd_DF, avg = True, MakeMins=True)  
    ending = ["xddot", "xdot","x"]
    smooth = ["Opt",  "Extended", "Unscented"] ##opt, ext, unsc = Smoothers
    time = np.linspace(0,2*np.pi, int(N))
    for i in range(3):
        for j in [1,2]:
            title = "MIN_"+ smooth[i]+"-"+ending[j]+tag+"-Obs"
            plotSSmoother(DFS[i], Trials[i,0], IdxLabs[i], time,  p = j, lab = True, save = True, 
                                title = title, truth = truth)
            
    print("New plots saved with new tag: "+ tag+"-Obs")
 
def TableOutline(tags):
    for tag in tags:
        df = pd.read_csv( "DF_-"+tag+".csv" )
        Clean_DF = df.drop(df.columns[df.columns.str.contains('unnamed', case=False)], axis=1)
        Min, Minis = MiniDF(PdLabsFull, Clean_DF, avg = True, MakeMins = True)
        print(tag)
        full = [ddXErrs, dXErrs, XErrs, LAErrs]
        AvgRows = Min[-3:]
        for j in range(4):
            l1,_ = full[j]
            l1f = l1+PdLabels
            Mint = Min[j:-3:4]
            Minitemp = Mint[l1f]
            print( Minitemp)
            print(AvgRows[l1f], "\n")
        input("Waiting...")

#tags = ["LIN-SM", "LIN-Med", "LIN-Lg", "LIN-XLg", "NHO-Sm", "NHO-Med", "NHO-Lg", "NHO-XLg"]
