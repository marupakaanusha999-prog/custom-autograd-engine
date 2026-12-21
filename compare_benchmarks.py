from benchmark_pytorch import benchmark_custom
from benchmark_pytorch import benchmark_pytorch
def compare_benchmarks(custom_model, pytorch_model, xs, ys, iterations=100):
    print("========================================")
    print("COMPARING BENCHMARKS")
    print("Iterations:", iterations)
    print("========================================")

    avg_forward_custom, avg_backward_custom, avg_total_custom = benchmark_custom(custom_model, xs, ys, iterations)
    avg_forward_pytorch, avg_backward_pytorch, avg_total_pytorch = benchmark_pytorch(pytorch_model, xs, ys, iterations)

    print("========================================")
    print("COMPARISON RESULTS")
    print("========================================")
    print(f"Custom Engine - Forward time: {avg_forward_custom:.4f} ms | Backward time: {avg_backward_custom:.4f} ms | Total time: {avg_total_custom:.4f} ms")
    print(f"PyTorch Engine - Forward time: {avg_forward_pytorch:.4f} ms | Backward time: {avg_backward_pytorch:.4f} ms | Total time: {avg_total_pytorch:.4f} ms") 
    print("Speed Ratio (Custom / PyTorch)_forward:", avg_forward_custom/avg_forward_pytorch if avg_forward_pytorch != 0 else float('inf'))
    print("Speed Ratio (Custom / PyTorch)_backward:", avg_backward_custom/avg_backward_pytorch if avg_backward_pytorch != 0 else float('inf'))
    print("Speed Ratio (Custom / PyTorch)_total:", avg_total_custom/avg_total_pytorch if avg_total_pytorch != 0 else float('inf'))

import torch
import torch.nn as nn
from nn import MLP

# Custom model
custom_model = MLP(3, [4, 4, 1])

# Equivalent PyTorch model
pytorch_model = nn.Sequential(
    nn.Linear(3, 4),
    nn.Tanh(),
    nn.Linear(4, 4),
    nn.Tanh(),
    nn.Linear(4, 1),
    nn.Tanh()
).double()

# Dataset
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]

ys = [1.0, -1.0, -1.0, 1.0]

# Verify parameter count
print("Custom parameters:", len(custom_model.parameters()))
print("PyTorch parameters:", sum(p.numel() for p in pytorch_model.parameters()))

# Run comparison
compare_benchmarks(custom_model, pytorch_model, xs, ys)