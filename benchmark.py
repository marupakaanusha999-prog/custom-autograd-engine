import time
from nn import MLP

x=[2.0,3.0,-1.0]
l = MLP(3,[4,4,1])
start = time.perf_counter()


# Forward propagation
for i in range(1000):
    l(x)

# Ending time
end = time.perf_counter()

# Performance calculations
total_time = end - start
average_time = total_time / 1000
average_ms = average_time * 1000
throughput = 1000 / total_time

# Benchmark report
print("========== FORWARD BENCHMARK ==========")
print("Architecture: 3 -> 4 -> 4 -> 1")
print("Number of parameters:", len(l.parameters()))
print("Iterations:", 1000)
print("Total execution time:", total_time, "seconds")
print("Average execution time:", average_ms, "milliseconds")
print("Forward passes per second:", throughput)
print("=======================================")

#----------------------------------------------BAckward propagation---------------------------------------------

total_backward_time = 0.0

for i in range(1000):

    # Forward propagation
    out = l(x)

    # Reset gradients
    for p in l.parameters():
        p.grad = 0.0

    # Measure backward propagation
    start = time.perf_counter()

    out.backward()

    end = time.perf_counter()

    total_backward_time += end - start

# Performance calculations
average_backward = total_backward_time / 1000
average_backward_ms = average_backward * 1000
throughput = 1000 / total_backward_time

print("========== BACKWARD BENCHMARK ==========")
print("Architecture: 3 -> 4 -> 4 -> 1")
print("Number of parameters:", len(l.parameters()))
print("Iterations:", 1000)
print("Total backward time:", total_backward_time, "seconds")
print("Average backward time:", average_backward_ms, "milliseconds")
print("Backward passes per second:", throughput)
print("========================================")

#----------------------------------------------Training Benchmark---------------------------------------------

import time
import random
from nn import MLP

random.seed(42)

j = MLP(3, [4, 4, 1])

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]

ys = [1.0, -1.0, -1.0, 1.0]

iterations = 100
learning_rate = 0.05

# Calculate initial loss
ypred = [j(x) for x in xs]
loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
initial_loss = loss.data

# Start training timer
start = time.perf_counter()

for k in range(iterations):

    # Forward propagation
    ypred = [j(x) for x in xs]

    # Calculate loss
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

    # Reset gradients
    for p in j.parameters():
        p.grad = 0.0

    # Backward propagation
    loss.backward()

    # Gradient descent
    for p in j.parameters():
        p.data -= learning_rate * p.grad

# Stop training timer
end = time.perf_counter()

# Calculate final loss
ypred = [j(x) for x in xs]
loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
final_loss = loss.data

# Performance calculations
total_training_time = end - start

average_iteration_ms = (total_training_time / iterations) * 1000

loss_reduction = ((initial_loss - final_loss) / initial_loss) * 100

throughput = iterations / total_training_time

# Benchmark report
print("========== TRAINING BENCHMARK ==========")
print("Architecture: 3 -> 4 -> 4 -> 1")
print("Number of parameters:", len(j.parameters()))
print("Training samples:", len(xs))
print("Iterations:", iterations)
print("Learning rate:", learning_rate)
print("Initial loss:", initial_loss)
print("Final loss:", final_loss)
print("Loss reduction:", loss_reduction, "%")
print("Total training time:", total_training_time, "seconds")
print("Average iteration time:", average_iteration_ms, "milliseconds")
print("Training iterations per second:", throughput)
print("========================================")