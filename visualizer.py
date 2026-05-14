import numpy as np
import matplotlib.pyplot as plt

def plot_destructive_interference():
    # Parameters
    x = np.linspace(0, 4 * np.pi, 1000)
    
    # Wave 1: Representing a 'Fact' (Phase = 0)
    y1 = 0.8 * np.sin(x)
    
    # Wave 2: Representing a 'Contradiction/Hallucination' (Phase = PI)
    y2 = 0.7 * np.sin(x + np.pi)
    
    # Resultant Wave: The 'Doubt' state
    y_res = y1 + y2
    
    plt.figure(figsize=(12, 6))
    plt.plot(x, y1, label='Fact (Phase 0)', color='blue', linestyle='--')
    plt.plot(x, y2, label='Contradiction (Phase PI)', color='red', linestyle='--')
    plt.plot(x, y_res, label='Resultant (Doubt Mechanism)', color='green', linewidth=3)
    
    plt.title('Destructive Interference: How CVNNs Eliminate Hallucinations', fontsize=14)
    plt.xlabel('Latent Space Dimension', fontsize=12)
    plt.ylabel('Activation Amplitude', fontsize=12)
    plt.axhline(0, color='black', linewidth=1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save the plot
    plt.savefig('interference_plot.png')
    print("Plot saved as interference_plot.png")
    # plt.show() # Disabled for sandbox

if __name__ == "__main__":
    plot_destructive_interference()
