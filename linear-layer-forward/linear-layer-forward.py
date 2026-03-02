def linear_layer_forward(X, W, b):
    """
    Compute the forward pass of a linear (fully connected) layer.
    """
    # Write code here
    # 1. Convert inputs to NumPy arrays to safely perform the math
    X_arr = np.asarray(X)
    W_arr = np.asarray(W)
    b_arr = np.asarray(b)
    
    # 2. Perform the matrix multiplication and bias addition
    Z_arr = X_arr @ W_arr + b_arr
    
    # 3. Convert the resulting array back to a Python list and return it
    return Z_arr.tolist()