from nn import MLP
import time
from benchmark_pytorch import benchmark_pytorch
from benchmark_pytorch import benchmark_custom
from statistics import median
import matplotlib.pyplot as plt
import torch.nn as nn
params = []
c_f,c_b,c_t,p_f,p_b,p_t = [],[],[],[],[],[]
l = [4,8,16,32,64]
for i in range(len(l)):
  k = MLP(3,[l[i],l[i],1])
  pytorch_model = nn.Sequential(
    nn.Linear(3, l[i]),nn.Tanh(),nn.Linear(l[i],l[i]),nn.Tanh(),nn.Linear(l[i],1),nn.Tanh()).double()
  print("========================================")
  print("Model", i + 1, "- Parameters:", len(k.parameters()))
  fc,bc,tc,fp,bp,tp = [],[],[],[],[],[]
  for _ in range(5):  # Run each benchmark 5 times
    forward_time_custom,backward_time_custom,total_time_custom = benchmark_custom(k, [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]], [1.0, -1.0, -1.0, 1.0])
    forward_time_pytorch,backward_time_pytorch,total_time_pytorch = benchmark_pytorch(pytorch_model, [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]], [1.0, -1.0, -1.0, 1.0])
    fc.append(forward_time_custom)
    bc.append(backward_time_custom)
    tc.append(total_time_custom)
    fp.append(forward_time_pytorch)
    tp.append(total_time_pytorch)
    bp.append(backward_time_pytorch)
  print("Forward Times (Custom):", median(fc))
  print("Forward Times (PyTorch):", median(fp))
  print("Total Times (Custom):", median(tc))
  print("Total Times (PyTorch):", median(tp))
  print("Backward Times (Custom):", median(bc))
  print("Backward Times ( PyTorch):", median(bp))
  params.append(len(k.parameters()))
  c_f.append(median(fc))
  c_b.append(median(bc))
  c_t.append(median(tc))
  p_f.append(median(fp))
  p_b.append(median(bp))
  p_t.append(median(tp))
# Forward Propagation
plt.figure()
plt.plot(params,c_f,marker = 'o',label = 'custom-engine')
plt.plot(params,p_f,marker = 'o',label = 'PyTorch')
plt.xlabel("No. of Parameters")
plt.ylabel("time in milliseconds")
plt.title("Forward Propagation")
plt.grid()
plt.legend()
plt.show()
# Backward Propagation
plt.figure()
plt.plot(params,c_b,marker = 'o',label = 'custom-engine')
plt.plot(params,p_b,marker = 'o',label = 'PyTorch')
plt.xlabel("No. of Parameters")
plt.ylabel("time in milliseconds")
plt.title("backward Propagation")
plt.grid()
plt.legend()
plt.show()
# Total Propagation
plt.figure()
plt.plot(params,c_t,marker = 'o',label = 'custom-engine')
plt.plot(params,p_t,marker = 'o',label = 'PyTorch')
plt.xlabel("No. of Parameters")
plt.ylabel("time in milliseconds")
plt.title("Total Propagation")
plt.grid()
plt.legend()
plt.show()
      