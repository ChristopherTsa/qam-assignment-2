import numpy as np
import pandas as pd
import statsmodels.api as sm

def tsregress(rx, f):
    """
    Performs time series regressions of N return series on K factors plus a constant (the constant is added as a regressor by default).
    
    Parameters:
    rx: A T x N DataFrame of excess returns.
    f: A T x K DataFrame of factors.
    
    Returns:
    alpha: N x 1 vector of alphas.
    beta: N x K matrix of betas.
    R2: N x 1 vector of time series (adjusted) R-squared values.
    tstata: N x 1 vector of t-statistics on alphas.
    tstatb: N x K matrix of t-statistics on betas.
    sigma: N x N variance-covariance matrix of residuals.
    """
    if f.shape[0] != rx.shape[0]:
        raise ValueError('tsregress error: factors and returns must be of the same length')
    
    T = rx.shape[0]
    N = rx.shape[1]
    K = f.shape[1]
    
    # Add a constant term for the intercept
    X = sm.add_constant(f)
    
    # Initialize output structures
    alpha = np.zeros(N)
    beta = np.zeros((N, K))
    R2 = np.zeros(N)
    tstata = np.zeros(N)
    tstatb = np.zeros((N, K))
    residuals = np.zeros_like(rx)
    
    for i in range(N):
        model = sm.OLS(rx.iloc[:, i], X).fit()
        alpha[i] = model.params[0]
        beta[i, :] = model.params[1:]
        R2[i] = model.rsquared_adj
        tstata[i] = model.tvalues[0]
        tstatb[i, :] = model.tvalues[1:]
        residuals[:, i] = model.resid
    
    # Calculate variance-covariance matrix of residuals    
    sigma = np.cov(residuals.T) * (T - 1) / (T - K - 1)
    
    return alpha, beta, R2, tstata, tstatb, sigma

# Example usage 
# alpha, beta, R2, tstata, tstatb, sigma = tsregress(rx, f)
