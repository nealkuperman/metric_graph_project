Work is inspired by John Fosters chapter on LU Factorization chapter in his textbook [Numerical Methods and Programming](https://johnfoster.pge.utexas.edu/numerical-methods-book/LinearAlgebra_LU.html). 



```python
import numpy as np
from scipy.linalg import lu

def lu_decomposition(matrix):
    """
    Computes the LU decomposition of a square matrix via Doolittle's algorithm (no pivoting) such that A = L @ U.

    Parameters:
        matrix (ndarray): A square matrix of shape (n, n)

    Returns:
        L (ndarray): Lower triangular matrix with 1s on the diagonal
        U (ndarray): Upper triangular matrix

    Notes:
        Does not use partial pivoting. Prefer plu_decomposition for numerical stability when pivots may be small or zero.
    """
    n = matrix.shape[0]
    L = np.eye(n, dtype=float)
    U = matrix.copy().astype(float)
    
    for i in range(n):
        for j in range(i + 1, n):
            # Calculate the multiplier factor
            factor = U[j, i] / U[i, i]
            L[j, i] = factor
            # Eliminate the entry below the pivot
            U[j, i:] -= factor * U[i, i:]
            
    return L, U


def plu_decomposition(A):
    """
    Computes the PLU decomposition of a square matrix via Doolittle's algorithm with partial pivoting such that P @ A = L @ U.

    Parameters:
        A (ndarray): A square matrix of shape (n, n)

    Returns:
        P (ndarray): Permutation matrix encoding the row swaps
        L (ndarray): Lower triangular matrix with 1s on the diagonal
        U (ndarray): Upper triangular matrix

    Raises:
        ValueError: If a zero pivot is encountered (matrix is singular).

    Notes:
        Partial pivoting selects the largest-magnitude entry in the active column as the pivot before elimination. SciPy's lu returns matrices satisfying A = P @ L @ U; The P returned by SciPy is the transpose of the P returned here.
    """
    n = A.shape[0]
    
    # Initialize matrices
    U = A.copy().astype(float)
    L = np.zeros((n, n), dtype=float)
    P = np.eye(n, dtype=float)
    
    for i in range(n):
        # 1. Partial Pivoting: Find the row index with the largest absolute value in the current column
        pivot_row = np.argmax(np.abs(U[i:, i])) + i
        
        # 2. Swap rows in U, P, and previously calculated columns of L if a swap is needed
        if pivot_row != i:
            # Swap rows in the Upper matrix
            U[[i, pivot_row], :] = U[[pivot_row, i], :]
            # Swap rows in the Permutation matrix
            P[[i, pivot_row], :] = P[[pivot_row, i], :]
            # Swap rows in the Lower matrix (only columns tracked up to the current iteration)
            if i > 0:
                L[[i, pivot_row], :i] = L[[pivot_row, i], :i]
        
        # 3. Fill the main diagonal of L with 1
        L[i, i] = 1.0
        
        # 4. Eliminate entries below the current pivot row
        for j in range(i + 1, n):
            if U[i, i] == 0:
                raise ValueError("Matrix is singular or near-singular and cannot be decomposed.")
                
            # Compute the multiplier factor
            factor = U[j, i] / U[i, i]
            
            # Record the factor in L
            L[j, i] = factor
            
            # Subtract the scaled pivot row from the row below in U
            U[j, i:] -= factor * U[i, i:]
            # Force the sub-diagonal element to be exactly 0 to eliminate floating-point noise
            U[j, i] = 0.0
            
    return P, L, U

def matrix_transpose(matrix):
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            matrix[i, j], matrix[j, i] = matrix[j, i], matrix[i, j]
    return matrix

if __name__ == "__main__":
    A = np.array([[2, 5, 8], 
                [5, 2, 2], 
                [7, 5, 6]], dtype=float)

    # SciPy PLU decomposition
    P_sci, L_sci, U_sci = lu(A)

    L_lu, U_lu = lu_decomposition(A)
    P_plu, L_plu, U_plu = plu_decomposition(A)


    print("--- SciPy Implementation ---")
    print("L (Lower Triangular):\n", L_sci)
    print("U (Upper Triangular):\n", U_sci)
    print("P (Permutation Matrix):\n", P_sci)
    print("Verification (A ≈ P @ L @ U):", np.allclose(A, P_sci @ L_sci @ U_sci))
    print("\n")

    print("--- Custom LU Implementation ---")
    print("L:\n", L_lu, "\n")
    print("U:\n", U_lu, "\n")
    print("Verification (A ≈ L @ U):", np.allclose(A, L_lu @ U_lu))
    print("\n")

    print("--- Custom PLU Implementation ---")
    print("Permutation Matrix P:\n", P_plu)
    print("\nLower Triangular Matrix L:\n", L_plu)
    print("\nUpper Triangular Matrix U:\n", U_plu)
    print("Verification (P @ A ≈ L @ U):", np.allclose(P_plu @ A, L_plu @ U_plu))
    print("\n")

    # SciPy uses A = P @ L @ U; custom uses P @ A = L @ U, so SciPy's P is custom's P.T
    print("--- SciPy vs Custom PLU ---")
    print("P match (SciPy P ≈ Custom P.T):", np.allclose(P_sci, P_plu.T))
    print("L match:", np.allclose(L_sci, L_plu))
    print("U match:", np.allclose(U_sci, U_plu))
```


Video Resources
- [Gaussian elimination](http://youtube.com/watch?v=RgnWMBpQPXk&list=PLkZjai-2Jcxlg-Z1roB0pUwFU-P58tvOx&index=12&t=16s)
- [Elementary matrices](https://www.youtube.com/watch?v=Nxs_OARoUgE&list=PLkZjai-2Jcxlg-Z1roB0pUwFU-P58tvOx&index=15)
- [LU decomposition](https://www.youtube.com/watch?v=j48z_nY-oB8&list=PLkZjai-2Jcxlg-Z1roB0pUwFU-P58tvOx&index=16)
- [Solving (LU)x = b](https://www.youtube.com/watch?v=o5viKb1jqhM&list=PLkZjai-2Jcxlg-Z1roB0pUwFU-P58tvOx&index=17)
- [LU Decomposition with Partial Pivoting](https://www.youtube.com/watch?v=WgaFycuL8z0)
- [Solving a System of Equations using PLU Factorization](https://www.youtube.com/watch?v=voVMJXqUBsg)