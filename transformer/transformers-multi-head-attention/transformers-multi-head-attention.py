import numpy as np

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                         W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray,
                         W_o: np.ndarray, num_heads: int) -> np.ndarray:
    """
    Returns projected multi-head attention outputs.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)

    batch, q_len, d_model = Q.shape 
    k_len = K.shape[1]
    d_k = d_model // num_heads 

    #1. Project
    Qp = Q @ W_q  # batch, q_len, d_model
    Kp = K @ W_k  # batch, k_len, d_model
    Vp = V @ W_v  # batch, k_len, d_model 

    #2. Split into heads 
    Qh = Qp.reshape(batch, q_len, num_heads, d_k).transpose(0, 2, 1, 3)
    Kh = Kp.reshape(batch, k_len, num_heads, d_k).transpose(0, 2, 1, 3)
    Vh = Vp.reshape(batch, k_len, num_heads, d_k).transpose(0, 2, 1, 3)

    #3. Scaled dot-product attention per head
    scores = Qh @ Kh.transpose(0, 1, 3, 2) / np.sqrt(d_k)  # (batch, heads, q_len, k_len)
    scores = scores - scores.max(axis=-1, keepdims=True)   # numerical stability
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims = True) 
    heads = weights @ Vh # (batch, heads, q_len, d_k) 

    #4. Merge heads: batch, q_len, d_model
    merged = heads.transpose(0,2,1,3).reshape(batch, q_len, d_model)

    #5. Output projection 
    
    return merged @ W_o