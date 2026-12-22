# Custom Autograd Engine & Neural Network Framework

A lightweight scalar automatic differentiation engine and
neural network framework implemented from scratch in Python.

This project explores the internal mechanisms of deep learning
frameworks by implementing computational graphs, reverse-mode
automatic differentiation, backpropagation, neural network
training, numerical gradient verification and performance
benchmarking.

Part of my **90 Days of AI Research Engineering Journey**.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Tests](https://img.shields.io/badge/Unit_Tests-24-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![CI](https://github.com/marupakaanusha999-prog/custom-autograd-engine/actions/workflows/tests.yml/badge.svg)
![Release](https://img.shields.io/github/v/release/marupakaanusha999-prog/custom-autograd-engine)
---

## 1. Project Objectives

- Understand the mathematical foundations of deep learning.
- Implement automatic differentiation from scratch.
- Build neural networks without external deep learning frameworks.
- Understand computational graphs and gradient propagation.
- Validate analytical gradients using numerical differentiation.
- Investigate numerical stability and edge cases.
- Benchmark computational performance.
- Develop AI research engineering skills.

---

## 2. Implemented Features

### Automatic Differentiation Engine

- Custom scalar Value class
- Operator overloading
- Addition, subtraction, multiplication and division
- Constant and variable exponentiation
- Exponential operations
- Numerically stable Tanh activation
- ReLU activation
- Computational dependency tracking
- Topological sorting
- Reverse-mode automatic differentiation
- Gradient accumulation
- Repeated backward propagation handling
- Numerical edge-case handling

### Neural Network Framework

- Neuron class
- Layer class
- Multilayer Perceptron (MLP)
- Random weight and bias initialization
- Trainable parameter management
- Forward propagation
- Backward propagation
- Sum of squared errors loss
- Gradient descent optimization

### Gradient Verification

- Central finite difference approximation
- Automatic gradient extraction
- Numerical gradient calculation
- Single-variable gradient verification
- Multi-variable gradient verification
- Neuron-level gradient verification
- Full MLP parameter verification
- Configurable numerical tolerance

### Software Testing

- Automated unit testing
- Arithmetic operation verification
- Activation function verification
- Shared computational graph testing
- Gradient accumulation testing
- Repeated backward propagation testing
- Numerical stability testing
- Invalid input and edge-case testing

### Performance Benchmarking

- Forward propagation execution time
- Backward propagation execution time
- Complete training execution time
- Average operation latency
- Computational throughput
- Training loss reduction
- PyTorch performance comparison
- Multiple-trial benchmarking
- Median execution time analysis
- Parameter scalability analysis

### Custom Optimizers

- Stochastic Gradient Descent (SGD)
- Adaptive Moment Estimation (Adam)
- First and second moment estimation
- Bias correction
- Adam numerical verification against PyTorch
- MLP training using SGD and Adam
- Optimizer convergence comparison
- Reproducible experiments using fixed random seeds

---

## 3. Project Architecture

```text
custom-autograd-engine/
│
├── engine.py
├── nn.py
├── visualization.py
├── test_engine.py
├── test_autogard.py
├── gradient_check.py
├── compare_pytorch.py
├── benchmark.py
├── train.py
│
├── computational_graph.svg
├── beforeBackpropagation.svg
├── afterBackpropagation.svg
├── graph_after_tanh.svg
├── neuron_graph.svg
├── neuron_graph_tanh.svg
├── mlp_graph.svg
├── mlp_loss_graph.svg
│
├── optimizer.py
├── benchmark_pytorch.py
├── benchmark_scalability.py
├── optimizer_comparison.py
├── optimizer_comparison.png
├── optimizer_results.csv
|
├── .gitignore
└── README.md
```

| File | Description |
|---|---|
| engine.py | Core automatic differentiation engine |
| nn.py | Neuron, Layer and MLP implementations |
| visualization.py | Computational graph visualization |
| gradient_check.py | Numerical gradient verification |
| test_autogard.py | Automated unit tests |
| test_engine.py | Engine verification experiments |
| compare_pytorch.py | Reference gradient comparison |
| benchmark.py | Performance benchmarking |
| train.py | Neural network training |
| optimizer.py | Custom SGD and Adam optimizers |
| benchmark_pytorch.py | PyTorch performance comparison |
| benchmark_scalability.py | Parameter scalability analysis |
| optimizer_comparison.py | Optimizer convergence comparison |
| optimizer_comparison.png | Convergence visualization |
| optimizer_results.csv | Experimental loss checkpoints |

---

## 4. Automatic Differentiation Example

```python
from engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

e = a * b
d = e + c
L = d * 2

L.backward()

print("Output:", L.data)
print("Gradient of a:", a.grad)
print("Gradient of b:", b.grad)
print("Gradient of c:", c.grad)
```

### Expected Output

```text
Output: 8.0
Gradient of a: -6.0
Gradient of b: 4.0
Gradient of c: 2.0
```

---

## 5. Computational Graph Visualization

The engine uses Graphviz to visualize mathematical operations,
computational dependencies, numerical values and gradients.

### Before Backpropagation

![Before Backpropagation](beforeBackpropagation.svg)

### After Backpropagation

![After Backpropagation](afterBackpropagation.svg)

### Neuron Computational Graph

![Neuron Graph](neuron_graph_tanh.svg)

### MLP Computational Graph

![MLP Graph](mlp_graph.svg)

---

## 6. Neural Network Architecture

```text
Input Layer (3)
       |
Hidden Layer (4)
       |
Hidden Layer (4)
       |
Output Layer (1)
```

| Component | Configuration |
|---|---|
| Input features | 3 |
| Hidden layers | 2 |
| Hidden neurons | 4, 4 |
| Output neurons | 1 |
| Activation | Tanh |
| Loss function | Sum of squared errors |
| Optimizer | Gradient descent,SGD and Adam |
| Benchmark learning rate | 0.05 |
| Training iterations | 100 |

### Parameter Distribution

| Layer | Weights | Biases | Total |
|---|---:|---:|---:|
| Layer 1 | 12 | 4 | 16 |
| Layer 2 | 16 | 4 | 20 |
| Layer 3 | 4 | 1 | 5 |
| Total | 32 | 9 | 41 |

---

## 7. Numerical Gradient Verification

Analytical gradients computed by the custom autograd engine
are compared against numerical gradients calculated using
central finite differences.

### Numerical Gradient Formula

```math
f'(x) \approx \frac{f(x+h)-f(x-h)}{2h}
```

### Verification Configuration

| Parameter | Value |
|---|---|
| Step size (h) | 1e-5 |
| Error tolerance | 1e-6 |
| MLP parameters | 41 |
| Verified gradients | 41/41 |

### Experimental Results

| Metric | Result |
|---|---|
| Maximum absolute error | 1.3915e-10 |
| Mean absolute error | 4.3112e-11 |
| Gradient verification | PASSED |

These results demonstrate agreement between automatic
differentiation and numerical gradient approximation for
the tested model and inputs.

---

## 8. Automated Unit Testing

The engine includes 24 automated unit tests covering arithmetic,
gradient correctness, activation functions and edge cases.

### Test Coverage Areas

- Addition and multiplication
- Subtraction and division
- Power operations
- Variable exponentiation
- Tanh activation
- Exponential function
- ReLU activation
- Shared graph gradient accumulation
- Repeated variable usage
- Repeated backward propagation
- Division by zero
- Invalid exponentiation
- Numerical stability
- Full MLP gradient verification

Run the test suite using:

```bash
python -m unittest test_autogard -v
```

---

## 9. Performance Benchmarking

Performance experiments measure the execution time of the
custom scalar automatic differentiation engine on a CPU.

### Forward Propagation

| Metric | Result |
|---|---:|
| Parameters | 41 |
| Iterations | 1,000 |
| Total execution time | 0.264832 s |
| Average execution time | 0.264832 ms |
| Forward passes per second | 3,775.98 |

### Backward Propagation

| Metric | Result |
|---|---:|
| Parameters | 41 |
| Iterations | 1,000 |
| Total execution time | 0.247763 s |
| Average execution time | 0.247763 ms |
| Backward passes per second | 4,036.11 |

### Training Performance

| Metric | Result |
|---|---:|
| Training samples | 4 |
| Trainable parameters | 41 |
| Training iterations | 100 |
| Learning rate | 0.05 |
| Random seed | 42 |
| Total training time | 0.441146 s |
| Average iteration time | 4.411461 ms |
| Training iterations per second | 226.68 |

### Performance Summary

| Operation | Average Latency |
|---|---:|
| Forward propagation | 0.264832 ms |
| Backward propagation | 0.247763 ms |
| Complete training iteration | 4.411461 ms |

Each training iteration includes processing all four samples,
loss calculation, gradient resetting, backpropagation and
parameter updates.

These measurements represent individual experimental runs.
Performance may vary depending on hardware, system load and
Python runtime conditions.

---

## 10. Training Experimental Results

The custom neural network was trained on a four-sample dataset
using gradient descent.

| Metric | Result |
|---|---:|
| Initial loss | 5.230518 |
| Final loss | 0.011434 |
| Loss reduction | 99.7814% |
| Training iterations | 100 |

### Loss Reduction

```text
Initial Loss : 5.230518
Final Loss   : 0.011434
Improvement  : 99.7814%
```

These results demonstrate successful gradient propagation
and parameter optimization on the training dataset.

Generalization to unseen data has not been evaluated.

---

## 11. Installation

Clone the repository:

```bash
git clone https://github.com/marupakaanusha999-prog/custom-autograd-engine.git
cd custom-autograd-engine
```
Install maatplotlib,pandas for plotting and showing data in table form

```bash
python -m pip install matplotlib pandas
```

Install Graphviz for visualization:

```bash
python -m pip install graphviz
```

Install PyTorch for reference comparison experiments:

```bash
python -m pip install torch
```

Graph visualization also requires the Graphviz system application.

The core autograd engine and neural network implementation
do not require PyTorch.

---

## 12. Usage

### Run Engine Verification

```bash
python test_engine.py
```

### Train the Neural Network

```bash
python train.py
```

### Run Numerical Gradient Verification

```bash
python gradient_check.py
```

### Run Automated Unit Tests

```bash
python -m unittest test_autogard -v
```

### Run Performance Benchmarks

```bash
python benchmark.py
```

### Run Reference PyTorch Comparison

```bash
python compare_pytorch.py
```
### Run PyTorch Performance Benchmarking

```bash
python benchmark_pytorch.py
```

### Run Scalability Analysis

```bash
python benchmark_scalability.py
```

### Run Optimizer Comparison

```bash
python optimizer_comparison.py
```
---

## 13. Development Roadmap

- [x] Scalar Value class
- [x] Arithmetic operator overloading
- [x] Computational graph visualization
- [x] Reverse-mode automatic differentiation
- [x] Topological sorting
- [x] Gradient accumulation
- [x] Neuron implementation
- [x] Layer implementation
- [x] Multilayer perceptron
- [x] Neural network training
- [x] Numerical gradient verification
- [x] Full MLP gradient verification
- [x] Automated unit testing
- [x] Numerically stable activation functions
- [x] Repeated backward propagation handling
- [x] Forward propagation benchmarking
- [x] Backward propagation benchmarking
- [x] Training performance benchmarking
- [ ] Identical parameter transfer to PyTorch
- [ ] Full MLP prediction comparison with PyTorch
- [ ] Full MLP gradient comparison with PyTorch
- [x] PyTorch performance benchmarking
- [x] Multiple-trial performance analysis
- [x] Training loss visualization
- [x] Custom SGD optimizer
- [x] Custom Adam optimizer
- [x] Parameter scalability analysis
- [x] Adam numerical verification against PyTorch
- [x] MLP training using Adam
- [x] MLP training using SGD
- [x] SGD versus Adam convergence analysis
- [x] Identical parameter initialization for SGD and Adam
- [x] Reproducible optimizer experiments
- [x] Experimental results export


### Future Research Extensions

- [ ] Identical parameter transfer to PyTorch
- [ ] Full MLP prediction comparison with PyTorch
- [ ] Full MLP gradient comparison with PyTorch
- [ ] Full-network optimizer parity with PyTorch
- [ ] Standalone momentum optimizer
- [ ] Tensor-based automatic differentiation
- [ ] Vectorized neural network operations
- [ ] Computational graph memory optimization
- [ ] Multiple-seed optimizer comparison
- [ ] Learning rate sensitivity analysis
- [ ] Expanded automated testing

---

## 14. Limitations

- Currently supports scalar operations rather than tensors.
- Python object creation introduces computational overhead.
- Does not support GPU acceleration.
- Does not support vectorized or parallel computation.
- Training experiments use a small four-sample dataset.
- Generalization performance has not been evaluated.
- PyTorch benchmarks compare scalar and batched tensor execution.
- Benchmark models use independently initialized parameters.
- Full MLP prediction and gradient parity with PyTorch remain future extensions.
- Adam numerical verification covers a limited scalar update sequence.
- Optimizer comparison uses a single random seed and learning rate.

---

## 15. Technologies

- Python
- Graphviz
- unittest
- PyTorch (reference comparison)
- Git and GitHub
- Matplotlib
- Pandas

---

## 16. Acknowledgements

The foundational implementation is inspired by Andrej
Karpathy's Neural Networks: Zero to Hero series and Micrograd.

- https://karpathy.ai/zero-to-hero.html
- https://github.com/karpathy/micrograd

The project extends this learning exercise with numerical
gradient verification, automated testing, numerical stability
improvements and performance benchmarking.

---

## 17. Author

**Marupaka Anusha**

B.Tech — Computer Science and Engineering (AI & ML)

Interests:

- Artificial Intelligence
- Deep Learning
- Large Language Models
- Automatic Differentiation
- AI Research Engineering

---

## 18. Project Status

**Completed — Project 1 of the 90-Day AI Research Engineering Journey**

The planned implementation, numerical verification,
performance benchmarking, scalability analysis and
optimizer convergence experiments are complete.

Future research extensions remain open.

Next project: GPT Language Model from Scratch.


## Performance and Scalability Benchmarking

The custom scalar autograd engine is benchmarked against PyTorch using five neural network architectures. Each benchmark uses 100 iterations and five repetitions, with median execution times reported.

| Parameters | Custom Engine (ms) | PyTorch (ms) | PyTorch Speedup |
|---:|---:|---:|---:|
| 41 | 2.2674 | 0.4833 | 4.69x |
| 113 | 6.2212 | 0.4715 | 13.19x |
| 353 | 25.4856 | 0.4376 | 58.24x |
| 1217 | 97.2120 | 0.4945 | 196.60x |
| 4481 | 446.9566 | 0.4482 | 997.15x |

### Key Findings

- PyTorch scales more efficiently than the Python-based scalar engine.
- Forward propagation accounts for most of the custom engine's execution time.
- The results demonstrate the performance advantages of optimized tensor operations over individual Python scalar operations.

Benchmark timings are hardware-dependent. The engines use different execution strategies and independently initialized parameters.

## Custom Optimizers

Implemented two optimizers from scratch without relying on PyTorch's optimization algorithms.

### SGD (Stochastic Gradient Descent)

- Gradient resetting.
- Parameter updates using gradient descent.
- Reusable optimizer interface.
- Verified through MLP training.

Training loss decreased from 5.921815 to 0.007406 by iteration 90, representing approximately 99.875% loss reduction on the training dataset.

### Adam (Adaptive Moment Estimation)

- First and second moment estimation.
- Gradient history tracking.
- Bias correction.
- Adaptive parameter updates.
- Numerical verification against PyTorch.

### Adam Numerical Verification

| Step | Custom Adam | PyTorch Adam | Absolute Error |
|---:|---:|---:|---:|
| 1 | -3.000999999997 | -3.000999999997 | 0.0 |
| 2 | -3.001144520526 | -3.001144520526 | 0.0 |
| 3 | -3.001693961282 | -3.001693961282 | 0.0 |

All three tested parameter updates matched PyTorch exactly.

## SGD vs Adam Convergence Analysis

Both custom optimizers were evaluated using identical
initial parameters, architecture, dataset and training budget.

### Experimental Configuration

| Configuration | Value |
|---|---|
| Architecture | 3 → 4 → 4 → 1 |
| Trainable parameters | 41 |
| Training samples | 4 |
| Epochs | 100 |
| Learning rate | 0.01 |
| Loss function | Sum of squared errors |
| Random seed | 42 |
| Initial parameters | Identical |

### Convergence Visualization

![SGD vs Adam Convergence](optimizer_comparison.png)

### Key Findings

- Both optimizers successfully reduced training loss.
- Adam achieved faster convergence over part of the tested experiment.
- Identical parameter initialization enabled a controlled comparison.
- Fixed random initialization supports reproducibility.

Results are specific to the tested configuration and do not
establish universal superiority of either optimizer.

Numerical results are available in optimizer_results.csv.

## Future Improvements

- Full MLP prediction and gradient parity with PyTorch.
- Full-network optimizer parity with PyTorch.
- Standalone momentum optimizer.
- Tensor-based automatic differentiation.
- Vectorized computation.
- Computational graph memory optimization.
- Multiple-seed optimizer comparison.
- Learning rate sensitivity analysis.
- Expanded automated testing.
