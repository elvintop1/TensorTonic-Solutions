def linear_layer_forward(X, W, b):
    N = len(X)          
    D_in = len(X[0])    
    D_out = len(W[0])   

    Z = [[0.0 for _ in range(D_out)] for _ in range(N)]
    
    for i in range(N):
        for j in range(D_out):
            
            dot_product = 0.0
            for k in range(D_in):
                dot_product += X[i][k] * W[k][j]
            Z[i][j] = dot_product + b[j]
            
    return Z