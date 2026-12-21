import torch
import torch.nn as nn
import time


def benchmark_pytorch(model, xs, ys, iterations=100):

    X = torch.tensor(xs, dtype=torch.float64)
    Y = torch.tensor(ys, dtype=torch.float64).reshape(-1, 1)

    # Warm-up iterations
    for _ in range(10):
        model.zero_grad()
        ypred = model(X)
        loss = ((ypred - Y) ** 2).sum()
        loss.backward()

    forward_time = 0.0
    backward_time = 0.0

    for _ in range(iterations):

        model.zero_grad()

        # Forward propagation
        start = time.perf_counter()

        ypred = model(X)
        loss = ((ypred - Y) ** 2).sum()

        end = time.perf_counter()
        forward_time += end - start

        # Backward propagation
        start = time.perf_counter()

        loss.backward()

        end = time.perf_counter()
        backward_time += end - start

    # Average time in milliseconds
    avg_forward = (forward_time / iterations) * 1000
    avg_backward = (backward_time / iterations) * 1000
    avg_total = avg_forward + avg_backward

    print("PYTORCH BENCHMARK")
    print("Iterations:", iterations)
    print(f"Forward time: {avg_forward:.4f} ms")
    print(f"Backward time: {avg_backward:.4f} ms")
    print(f"Total time: {avg_total:.4f} ms")

    return avg_forward, avg_backward, avg_total
from nn import MLP

import time

def benchmark_custom(model, xs, ys, iterations=100):

    # Warm-up iterations
    for _ in range(10):

        for p in model.parameters():
            p.grad = 0.0

        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
        loss.backward()

    forward_time = 0.0
    backward_time = 0.0

    for _ in range(iterations):

        # Reset gradients
        for p in model.parameters():
            p.grad = 0.0

        # Forward propagation
        start = time.perf_counter()

        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

        end = time.perf_counter()
        forward_time += end - start

        # Backward propagation
        start = time.perf_counter()

        loss.backward()

        end = time.perf_counter()
        backward_time += end - start

    # Average time in milliseconds
    avg_forward = (forward_time / iterations) * 1000
    avg_backward = (backward_time / iterations) * 1000
    avg_total = avg_forward + avg_backward

    # Benchmark report
    print("CUSTOM ENGINE BENCHMARK")
    print("Iterations:", iterations)
    print(f"Forward time: {avg_forward:.4f} ms")
    print(f"Backward time: {avg_backward:.4f} ms")
    print(f"Total time: {avg_total:.4f} ms")

    return avg_forward, avg_backward, avg_total
