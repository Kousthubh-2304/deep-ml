import numpy as np

def posterior(X, y, m0, S0, sigma2):
    SN = np.linalg.inv(np.linalg.inv(S0) + X.T @ X / sigma2)
    mN = SN @ (np.linalg.solve(S0, m0) + X.T @ y / sigma2)
    return mN, SN

def sequential_posterior(X, y, m0, S0, sigma2):
    # return (mN, SN, means)
    means = []
    mean = np.asarray(m0).reshape(-1)
    covariance = np.asarray(S0)
    for i in range(len(y)):
        mean, covariance = posterior(X[i:i+1],y[i:i+1],mean,covariance,sigma2)
        means.append(mean.copy())
    return mean, covariance, np.array(means)
    
def predictive(X_test, mN, SN, sigma2):
    # return (mean, var)
    mean = X_test @ mN
    var = sigma2 + np.sum((X_test @ SN) * X_test, axis=1)
    return mean, var