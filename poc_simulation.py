import numpy as np

def simulate_cvnn_vs_real():
    print("--- CVNN vs Real NN: Hallucination Reduction Simulation ---")
    
    # Concept: A fact (0.8 strength) and a contradictory hallucination (0.7 strength)
    fact_strength = 0.8
    hallucination_strength = 0.7
    
    # 1. Traditional Real-Valued Summation (What current LLMs do)
    # They often average or sum, leading to high confidence in a "mixed" state
    real_output = (fact_strength + hallucination_strength) / 2
    print(f"Traditional Real Output Confidence: {real_output:.2f} (High confidence, likely hallucination)")
    
    # 2. Complex-Valued Representation (The Proposal)
    # Fact is at Phase 0, Hallucination is at Phase PI (Contradiction)
    fact_complex = fact_strength * np.exp(1j * 0)
    hallucination_complex = hallucination_strength * np.exp(1j * np.pi) # 180 degrees out of phase
    
    # Summing in complex space (Interference)
    complex_sum = fact_complex + hallucination_complex
    cvnn_output_strength = np.abs(complex_sum)
    
    print(f"CVNN Output Confidence: {cvnn_output_strength:.2f} (Low confidence, 'Doubt' mechanism triggered)")
    
    if cvnn_output_strength < 0.2:
        print("Result: Hallucination Canceled via Destructive Interference.")
    else:
        print("Result: Confidence significantly reduced.")

if __name__ == "__main__":
    simulate_cvnn_vs_real()
