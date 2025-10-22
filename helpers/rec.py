import numpy as np
from scipy.linalg import eigh
from scipy.linalg import eigvalsh

def cov_matrix(x):
    """
    Compute covariance matrix from 1D quantum probabilites vector (for single u)
    
    """
    A = - np.outer(x, x)
    
    np.fill_diagonal(A, x * (1 - x))
    
    return A

def gram_matrix(x):
    """
    Compute gram matrix from 1D quantum probabilites vector (for single u)
    
    """
    return np.outer(x, x)

def eigentask(x, r):
    """
    Compute eigentask from 1D quantum probabilites vector (for single u)
    and the corresponding eigenvectors r from the generalized eigenvalue problem V r = beta_squared G r
    
    """
    y = 0
    
    for i in range(len(x)):
        y += r[i] * x[i]
        
    return y

# Load ideal probabilities x(u) of last layer qubits as N x K array 
# N: number of classical samples u; sampled evenly from space of interest (i.e. spiral dataset); assume N >> K
# K: number of output features; all K output features are probabilities and should sum to 1; for one ancilla
# qubit we have K=2; corresponding to the probabilities of 0 an 1; for L measured qubits we have K = 2^L

def compute_rec(x):

    assert np.allclose(x.sum(axis=1), 1, rtol=1e-3, atol=1e-3), "Not all probabilities sum to 1"

    N = len(x[:,0])
    K = len(x[0,:])

    # Calculate V and G as averages of gram and cov matrix over number of samples

    V = np.zeros((K,K))
    G = np.zeros((K,K))

    for i in range(N):
        V += cov_matrix(x[i,:])
        G += gram_matrix(x[i,:])

    V /= N
    G /= N

    assert np.allclose(V, V.T) and np.isreal(V).all(), "Matrix V is not real symmetric"
    assert np.allclose(G, G.T) and np.isreal(G).all(), "Matrix G is not real symmetric"

    assert np.linalg.matrix_rank(G) == K, "Matrix G is not full rank"

    # Check if G is well-conditioned so no problems will occur when calculating the inverse

    eps = np.finfo(float).eps
    n = G.shape[0]
    eig = eigvalsh(G)
    lam_min, lam_max = eig[0], eig[-1]
    #cond = lam_max / max(lam_min, 0)
    cond = lam_max / max(lam_min, 1e-8)
    tol = n * eps * lam_max          # common heuristic (relative to largest eigenvalue)

    print(tol, lam_min, cond)
    print(G)

    if lam_min <= tol:
        print("G is numerically singular or ill-conditioned (treat small eigenvalues as zero).")
    elif cond > 1e12:
        print("G is ill-conditioned (condition number > 1e12).")
    else:
        print("G appears well-conditioned for double precision.")
        
    # Solve generalized eigenvalue problem (eigh assumes matrices are real symmetric or hermitian)

    beta_squared, r = eigh(V,G)

    return beta_squared, r

def compute_eigentask(beta_squared, shot_values):

    K = len(beta_squared)

    #TODO check if necessary condition
    #assert np.all(beta_squared >= 0), "eigvals contain negative values"
    assert np.all(beta_squared >= -1e-8), "eigvals contain negative values"

    assert np.all(len(beta_squared) == K)

    # Number of shots S for which REC should be calculated; max REC for infinite S is always K
    S_range = [100,1000]

    if shot_values is not None:
        S_range = shot_values

    # Calculate REC values
    REC = np.zeros(len(S_range))

    for j,S in enumerate(S_range):
        for i in range(K):
            print(j,S)
            REC[j] += 1 / (1 + (beta_squared[i] / S))
            

    #TODO plot REC for different S for randomly initialized QNN's of different size (modules/ancilla qubits)
    # do the same for the models prosttraining, check beta spectrum and eigentasks for both cases;
    # when plotting the eigentask with the lowest beta_squared value, we expect to see something like a spiral for the posttrained model 

    return REC

