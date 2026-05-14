import torch
import torch.nn as nn
import torch.nn.functional as F

class ComplexSelfAttention(nn.Module):
    """
    A simplified Complex-Valued Self-Attention Block.
    Demonstrates how phase-based interference works in Transformers.
    """
    def __init__(self, embed_dim):
        super(ComplexSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        
        # Complex weights for Q, K, V
        self.q_real = nn.Linear(embed_dim, embed_dim)
        self.q_imag = nn.Linear(embed_dim, embed_dim)
        
        self.k_real = nn.Linear(embed_dim, embed_dim)
        self.k_imag = nn.Linear(embed_dim, embed_dim)
        
        self.v_real = nn.Linear(embed_dim, embed_dim)
        self.v_imag = nn.Linear(embed_dim, embed_dim)

    def forward(self, x_real, x_imag):
        # 1. Complex Linear Projections
        # Q = (q_r + iq_i)(x_r + ix_i)
        Q_r = self.q_real(x_real) - self.q_imag(x_imag)
        Q_i = self.q_real(x_imag) + self.q_imag(x_real)
        
        K_r = self.k_real(x_real) - self.k_imag(x_imag)
        K_i = self.k_real(x_imag) + self.k_imag(x_real)
        
        # 2. Complex Dot-Product Attention (Simplified)
        # Score = Q * K_conj = (Q_r + iQ_i)(K_r - iK_i)
        attn_r = torch.matmul(Q_r, K_r.transpose(-2, -1)) + torch.matmul(Q_i, K_i.transpose(-2, -1))
        attn_i = torch.matmul(Q_i, K_r.transpose(-2, -1)) - torch.matmul(Q_r, K_i.transpose(-2, -1))
        
        # Normalize
        attn_r = attn_r / (self.embed_dim ** 0.5)
        attn_i = attn_i / (self.embed_dim ** 0.5)
        
        # Softmax is applied to the Magnitude (The 'Wave Function Collapse')
        magnitude = torch.sqrt(attn_r**2 + attn_i**2)
        attn_weights = F.softmax(magnitude, dim=-1)
        
        print("Complex Attention Weights Calculated Successfully.")
        print("Note: The Phase (attn_i) preserves the 'Direction of Doubt' during computation.")
        return attn_weights

if __name__ == "__main__":
    embed_dim = 128
    seq_len = 10
    x_r = torch.randn(1, seq_len, embed_dim)
    x_i = torch.randn(1, seq_len, embed_dim)
    
    model = ComplexSelfAttention(embed_dim)
    weights = model(x_r, x_i)
    print(f"Attention Weights Shape: {weights.shape}")
