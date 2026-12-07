# Custom Autograd Engine & Neural Network Framework

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)
![Deep Learning](https://img.shields.io/badge/Domain-Deep%20Learning-green)

A lightweight scalar automatic differentiation engine and neural network framework implemented from scratch in Python.

This project explores the internal mechanisms of deep learning frameworks such as PyTorch by implementing computational graphs, automatic differentiation, backpropagation and neural network training without relying on external deep learning frameworks for training.

Part of my **90 Days of AI Research Engineering** journey.

## Objectives

- Understand the mathematical foundations of deep learning.
- Implement automatic differentiation from scratch.
- Understand computational graphs and gradient propagation.
- Build neural networks without prebuilt deep learning layers.
- Verify gradient correctness against established frameworks.
- Develop research engineering and software engineering skills.

## Implemented Features

### Automatic Differentiation Engine

- Custom scalar Value class
- Operator overloading
- Addition, subtraction, multiplication and division
- Power and exponential operations
- Tanh activation
- Computational dependency tracking
- Gradient accumulation
- Topological sorting
- Reverse-mode automatic differentiation
- Automatic backpropagation

### Computational Graph Visualization

- Recursive graph traversal
- Operation and value nodes
- Forward computation visualization
- Gradient visualization using Graphviz

### Neural Network Framework

- Neuron class
- Layer class
- Multilayer perceptron (MLP)
- Random weight and bias initialization
- Parameter management
- Forward propagation
- Sum of squared errors loss
- Gradient descent optimization

## Project Architecture

```text
custom-autograd-engine/
├── engine.py
├── visualization.py
├── test_engine.py
├── compare_pytorch.py
├── nn.py
├── train.py
├── computational_graph.svg
└── README.md
```
## Computational Graph Visualization

### Before Backpropagation

All gradients are initialized to zero during the forward pass.

![Before Backpropagation](beforeBackpropagation.svg)

### After Backpropagation

The custom autograd engine computes gradients using
reverse-mode automatic differentiation and the chain rule.

![After
Backpropagation](afterBackpropagation.svg)

This demonstrates automatic gradient propagation
through the computational graph.

The computational graph represents mathematical operations, dependencies, numerical values and gradients.

## Neural Network Architecture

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
| Trainable parameters | 41 |
| Activation | Tanh |
| Loss | Sum of squared errors |
| Optimizer | Gradient descent |
| Learning rate | 0.01 |
| Training iterations | 100 |

## Experimental Results

The custom neural network was trained on a small dataset containing four samples.

| Metric | Result |
|---|---:|
| Initial loss | 5.347911 |
| Loss at iteration 99 | 0.068778 |
| Loss reduction | 98.71% |
| Training classification accuracy | 100% |

### Final Predictions

| Target | Prediction |
|---:|---:|
| 1.0 | 0.8633 |
| -1.0 | -0.8469 |
| -1.0 | -0.8977 |
| 1.0 | 0.8773 |

The experiment demonstrates successful gradient propagation and parameter optimization using the custom autograd engine.

## Installation

Clone the repository:

```bash
git clone https://github.com/marupakaanusha999-prog/custom-autograd-engine.git
cd custom-autograd-engine
```

Install the visualization dependency:

```bash
pip install graphviz
```

Install PyTorch if running the gradient comparison:

```bash
pip install torch
```

Graph visualization also requires the Graphviz system application.

## Usage

Run the computational graph example:

```bash
python test_engine.py
```

Run the PyTorch comparison:

```bash
python compare_pytorch.py
```

Train the neural network:

```bash
python train.py
```

## Development Journey

| Day | Milestone |
|---|---|
| Day 1 | Custom Value class and arithmetic operations |
| Day 2 | Computational graph visualization |
| Day 3 | Topological sorting and automatic backpropagation |
| Day 4 | Neuron implementation and gradient comparison experiments |
| Day 5 | Multilayer perceptron and successful neural network training |

## Future Improvements

- [ ] Numerical gradient checking
- [ ] Automated unit tests
- [ ] Additional activation functions
- [ ] Gradient resetting utilities
- [ ] Momentum optimizer
- [ ] Adam optimizer
- [ ] Training loss visualization
- [ ] Performance benchmarking
- [ ] Extended PyTorch gradient verification
- [ ] Evaluation on larger datasets
- [ ] Tensor-based automatic differentiation

## Limitations

- Currently supports scalar operations.
- Does not support GPU acceleration.
- Training results are based on a small four-sample dataset.
- Performance on unseen data has not been evaluated.
- Comprehensive gradient correctness tests are still in development.
- Experimental results may vary depending on random initialization.

## Technologies

- Python
- Graphviz
- PyTorch (reference gradient comparison)

## Acknowledgements

The foundational implementation is inspired by Andrej Karpathy's Neural Networks: Zero to Hero series and Micrograd project.

- https://karpathy.ai/zero-to-hero.html
- https://github.com/karpathy/micrograd

## Author

Marupaka Anusha

B.Tech — Computer Science and Engineering (AI & ML)

Exploring deep learning, large language models and AI research engineering.

## Project Status

Under active development.