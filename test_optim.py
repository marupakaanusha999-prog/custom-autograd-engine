import torch
from nn import MLP
from engine import Value
from optimizer import Adam,SGD
q = Value(-3.0)
p = torch.tensor([-3.0],dtype = torch.float64,requires_grad = True)
o = torch.optim.Adam([p],lr = 0.001)
o1 = Adam([q],lr = 0.001)
l = [3.0,-2.0,4.0]
for i in range(len(l)):
  o.zero_grad()
  o1.zero_grad()
  p.grad = torch.tensor([l[i]],dtype = torch.float64)
  q.grad = l[i]
  o.step()
  o1.step()

  print("\nStep:", i+1)

  print("PyTorch t:", o.state[p]["step"].item())
  print("Custom t:", o1.t)

  print("PyTorch m:", o.state[p]["exp_avg"].item())
  print("Custom m:", o1.m[0])

  print("PyTorch v:", o.state[p]["exp_avg_sq"].item())
  print("Custom v:", o1.v[0])

  print("PyTorch parameter:", p.item())
  print("Custom parameter:", q.data)

  error = abs(p.item() - q.data)
  print("Absolute error:", error)

  assert error < 1e-10

print("\nAll tests passed!")
