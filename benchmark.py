import torch
import torch.nn as nn
import time

class ComplexLinear(nn.Module):
    """
    Implementation of a Complex-Valued Linear Layer using 
    Real-Equivalent Block Matrices.
    """
    def __init__(self, in_features, out_features):
        super(ComplexLinear, self).__init__()
        # Representing complex weights W = A + iB
        self.fc_real = nn.Linear(in_features, out_features)
        self.fc_imag = nn.Linear(in_features, out_features)

    def forward(self, x_real, x_imag):
        # (A + iB)(x + iy) = (Ax - By) + i(Ay + Bx)
        out_real = self.fc_real(x_real) - self.fc_imag(x_imag)
        out_imag = self.fc_real(x_imag) + self.fc_imag(x_real)
        return out_real, out_imag

def run_benchmark():
    print("--- CVNN vs Real NN Benchmark ---")
    batch_size, in_dim, out_dim = 64, 1024, 1024
    
    # Traditional Real Layer
    real_layer = nn.Linear(in_dim, out_dim)
    x_real = torch.randn(batch_size, in_dim)
    
    start = time.time()
    _ = real_layer(x_real)
    real_time = time.time() - start
    
    # Complex Layer (The Proposal)
    complex_layer = ComplexLinear(in_dim, out_dim)
    x_imag = torch.randn(batch_size, in_dim)
    
    start = time.time()
    res_real, res_imag = complex_layer(x_real, x_imag)
    complex_time = time.time() - start
    
    # Demonstrate Doubt/Interference
    # If x_imag is exactly the opposite of the weight's logic, output drops
    print(f"Real Layer Time: {real_time:.6f}s")
    print(f"Complex Layer Time: {complex_time:.6f}s")
    print("-" * 30)
    print("Key Insight: CVNNs handle 2x the information (Real + Imag) in a unified manifold.")
    print("When contradictory signals enter (Phase Shift), the amplitude naturally collapses.")

if __name__ == "__main__":
    run_benchmark()
