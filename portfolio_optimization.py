import numpy as np
from cvxopt import matrix, solvers

# Define the quadprog function
def quadprog(H, f, L=None, k=None, Aeq=None, beq=None, lb=None, ub=None):
    """
    performs quadratic optimization
    """
    # Function implementation
    n_var = H.shape[1]

    P = matrix(H, tc='d')
    q = matrix(f, tc='d')

    if L is not None or k is not None:
        assert(k is not None and L is not None)
        if lb is not None:
            L = np.vstack([L, -np.eye(n_var)])
            k = np.vstack([k, -lb])

        if ub is not None:
            L = np.vstack([L, np.eye(n_var)])
            k = np.vstack([k, ub])

        L = matrix(L, tc='d')
        k = matrix(k, tc='d')

    if Aeq is not None or beq is not None:
        assert(Aeq is not None and beq is not None)
        Aeq = matrix(Aeq, tc='d')
        beq = matrix(beq, tc='d')

    # Suppress solver output
    solvers.options['show_progress'] = False

    sol = solvers.qp(P, q, L, k, Aeq, beq)

    return np.array(sol['x'])

# Define the MeanVarGamma function
def MeanVarGamma(Covariance, ExpectedValues, Gamma, Constr=0, LB=None, UB=None):
    """
    Perform Mean-Variance optimization for N risky assets given a coefficient of variance aversion (Gamma).

    Parameters:
    Covariance (array-like): Variance-covariance matrix of returns.
    ExpectedValues (array-like): Vector of expected returns.
    Gamma (float): Variance aversion parameter.

    Optional Parameters:
    Constr (int, default=0): Type of constraints:
        - 0: Unconstrained optimization.
        - 1: No-short selling constraint.
        - 2: Constraint optimization with general constraints (need to specify LB and UB).
    LB (array-like, optional): Nx1 vector of lower bounds on portfolio weights.
    UB (array-like, optional): Nx1 vector of upper bounds on portfolio weights.

    Returns:
    ExpectedValue (float): Expected return of the optimal portfolio.
    Volatility (float): Volatility of the optimal portfolio.
    Composition (array): Composition of the optimal portfolio.

    The function handles three cases:
    CASE I. Unconstrained optimization (Constr=0, no LB or UB input).
    CASE II. No-short selling constraint (Constr=1, no LB or UB input).
    CASE III. Constraint optimization with general constraints (Const=2 LB and UB provided).

    Note: LB and UB should be provided for CASE III only.
    """
    # Function implementation
    
    NumAssets = Covariance.shape[0]
    FirstDegree = -(1 / Gamma) * ExpectedValues
    SecondDegree = Covariance
    Aeq = np.ones((1, NumAssets))
    beq = 1

    if Constr == 0:
        A = np.eye(NumAssets)
        b = np.ones((NumAssets, 1)) * 1000  # the problem is unconstrained here
        x0 = np.ones(NumAssets) / NumAssets
    elif Constr == 1:
        A = -np.eye(NumAssets)  # no-short constraint
        b = np.zeros((NumAssets, 1))
        x0 = np.ones(NumAssets) / NumAssets
    else:
        A = np.vstack((np.eye(NumAssets), -np.eye(NumAssets)))
        b = np.vstack((UB, -LB))  # the problem is constrained here and reflects specified upper and lower bounds
        x0 = np.ones(NumAssets) / NumAssets

    opt_result = quadprog(SecondDegree, FirstDegree, L=A, k=b, Aeq=Aeq, beq=beq)

    Composition = opt_result.ravel()
    ExpectedValue = Composition.T @ ExpectedValues
    Volatility = np.sqrt(Composition.T @ Covariance @ Composition)

    return ExpectedValue, Volatility, Composition
    
    
# Define the MeanVarTarget function
def MeanVarTarget(Covariance, ExpectedValues, Target, Constr=0, LB=None, UB=None):
    """
    This function performs Mean-Variance optimization given N risky asset for a given target return 

    Parameters:
    Covariance (array-like): Variance-covariance matrix of returns.
    ExpectedValues (array-like): Vector of expected returns.
    Target (float): target expected return .

    Optional Parameters:
    Constr (int, default=0): Type of constraints:
        - 0: Unconstrained optimization.
        - 1: No-short selling constraint.
        - 2: Constraint optimization with general constraints (need to specify LB and UB).
    LB (array-like, optional): Nx1 vector of lower bounds on portfolio weights.
    UB (array-like, optional): Nx1 vector of upper bounds on portfolio weights.

    Returns:
    ExpectedValue (float): Expected return of the optimal portfolio.
    Volatility (float): Volatility of the optimal portfolio.
    Composition (array): Composition of the optimal portfolio.

    The function handles three cases:
    CASE I. Unconstrained optimization (Constr=0, no LB or UB input).
    CASE II. No-short selling constraint (Constr=1, no LB or UB input).
    CASE III. Constraint optimization with general constraints (Constr=2, LB and UB provided).

    Note: LB and UB should be provided for CASE III only.
    """
    # Function implementation
    NumAssets = Covariance.shape[0]
    FirstDegree = np.zeros(NumAssets)
    SecondDegree = Covariance
    Aeq = np.vstack((np.ones((1, NumAssets)), ExpectedValues))
    beq = np.array([1.0, Target])

    # Define constraints based on Constr parameter
    if Constr == 0:
        A = None
        b = None
    elif Constr == 1:
        A = -np.eye(NumAssets)
        b = np.zeros(NumAssets)
    else:
        A = np.vstack((np.eye(NumAssets), -np.eye(NumAssets)))
        b = np.concatenate((UB, -LB))
    
    try:
        opt_result = quadprog(SecondDegree, FirstDegree, L=A, k=b, Aeq=Aeq, beq=beq, lb=LB, ub=UB)
    except ValueError as e:
        print(f"Optimization failed: {e}")
        return None, None, None
    
    Composition = opt_result.ravel()
    ExpectedValue = np.dot(Composition, ExpectedValues)
    Volatility = np.sqrt(np.dot(Composition.T, np.dot(Covariance, Composition)))

    return ExpectedValue, Volatility, Composition


# Define the PortfolioFC function
def PortfolioFC(beta, constraints, sigma, covariance, expected_values, gamma=None):
    """
    Portfolio optimization subject to specified factor exposures 

    This function returns:

    ExpectedValue:   expected return of the optimal portfolio
    Volatility:      the volatility of the optimal portfolio                                              
    Composition:     the composition of the optimal portfolio

    Inputs are: 
    beta:             N x K matrix of betas (factor loadings)
    constraints       Kx1 vector of constraints on portfolio factor loadings
    sigma:            N x N variance-covariance matrix of residuals
    Covariance:       N x N variance-covariance matrix of asset returns 
    ExpectedValues:   N x 1 vector of expected asset returns 
    Gamma             variance aversion coefficient 

    The function deals with the following two cases

    CASE I. Select the porfolio with minimum idiosyncratic risk (among all
    portfolios that satisfy the specified factor exposures). In this case you should not input any value for Gamma

    CASE II. Select the porfolio that maximizes the mean variance objective
    function E(R_p)-0.5*Gamma*Var(R_p) subject to the constraint on the factor exposure for  R_p. In this case you should provide
     a specific value for Gamma
    """
    # Function implementation
    NumAssets = beta.shape[0]
    Aeq = np.vstack((np.ones(NumAssets), beta.T))
    beq = np.hstack((1, constraints))
    if gamma is None:
        SecondDegree = sigma
        FirstDegree = np.zeros(NumAssets)
    else:
        SecondDegree = covariance
        FirstDegree = -(1 / gamma) * expected_values

    #lb = None  # No lower bounds specified in this case
    #ub = None  # No upper bounds specified in this case
    x0 = np.ones(NumAssets) / NumAssets

    A = np.eye(NumAssets)
    b = np.ones(NumAssets) * 1000

    # Composition = quadprog(SecondDegree, FirstDegree, None, None, Aeq, beq)
    Composition = quadprog(SecondDegree, FirstDegree, A, b, Aeq, beq)

    ExpectedValue = Composition.T.dot(expected_values)
    Volatility = np.sqrt(Composition.T.dot(covariance).dot(Composition))

    return ExpectedValue, Volatility, Composition.flatten()
