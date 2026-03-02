def linear_layer_forward(X, W, b):
    # Determine the dimensions of our matrices
    N = len(X)          # Number of examples (batch size)
    D_in = len(X[0])    # Input dimension (number of features per example)
    D_out = len(W[0])   # Output dimension (number of neurons in this layer)
    
    # Initialize the output matrix Z with zeros
    # It will have N rows and D_out columns
    Z = [[0.0 for _ in range(D_out)] for _ in range(N)]
    
    # 1. Loop over every example in the batch (Rows of X)
    for i in range(N):
        # 2. Loop over every neuron/output dimension (Columns of W)
        for j in range(D_out):
            
            # 3. Compute the dot product of X's row 'i' and W's column 'j'
            dot_product = 0.0
            for k in range(D_in):
                dot_product += X[i][k] * W[k][j]
            
            # 4. Add the bias for this specific output neuron and store it
            Z[i][j] = dot_product + b[j]
            
    return Z