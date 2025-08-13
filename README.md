# OptimizedKalmanSmoothing
Optimization-based Kalman Smoothing class for linear and nonlinear schemes. Includes code to compare against an Unscented Kalman Smoothing implementation for parametrized smoothing test cases.

Core Code Files are DataReader & KalmanCore
DataReader includes CompleteRun, which is utilized by KalmanNHO and KalmanSine to run tests between the Optimized and Unscented implementations (Users will have to download the Unscented implementation by pykalman on to their machine/environment)

Code will produce plots of the best trials when looking at the different elements of the state space and produce plots for comparison between the implementations.

KalmanCore includes the code necessary for the OptKalmanSmoother class and by extension the ExtKalmanSmoother class, which is equivalent to the OKS with the epochs parameter set to 1. 
There are also helper functions for creating new test cases.
