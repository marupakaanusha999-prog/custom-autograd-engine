class SGD:
  def __init__(self,parameters,lr):
    self.parameters = parameters
    self.lr = lr
  def zero_grad(self):
    for p in self.parameters:
          p.grad = 0.0 
  def step(self):
    for p in self.parameters:
      p.data = p.data -self.lr*p.grad
      
class Adam:
  def __init__(self,parameters,lr = 0.001,beta1 = 0.9,beta2= 0.999,eps=1e-8):
    self.parameters = parameters       
    self.lr = lr                       #learning rate = 0.001(default value)
    self.beta1 = beta1                 #beta1 = gradient decay rate
    self.beta2 = beta2                 #beta2 = squared gradient decay rate
    self.eps = eps                     #eps = numerical stability
    self.m = [0.0 for p in self.parameters] # first moment
    self.v = [0.0 for p in self.parameters] # second moment
    self.t = 0                              # step counter
  def zero_grad(self):
    for p in self.parameters:
      p.grad = 0.0
  def step(self):
    self.t = self.t +1
    for i,p in enumerate(self.parameters):
      g = p.grad
      self.m[i] = self.beta1 *self.m[i]+(1-self.beta1)*g
      g2 = g**2
      self.v[i] = self.beta2*self.v[i]+(1-self.beta2)*g2
      m_hat = self.m[i]/(1-self.beta1**self.t)
      v_hat = self.v[i]/(1-self.beta2**self.t)
      p.data -= self.lr * m_hat / (v_hat**0.5 + self.eps)
      
#testing sgd
from engine import Value
p = Value(-3.0)
p.grad = 3.0
o = SGD([p],lr = 0.05)
o.step()
print(p.data)
o.zero_grad()
print(p.grad)
# MLP testing
from nn import MLP
x = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
y = [1.0, -1.0, -1.0, 1.0]
n = MLP(3,[4,4,1])
o = SGD(n.parameters(),lr = 0.05)

iterations = 100
for i in range(iterations):
  o.zero_grad()
  ypred = [n(xs) for xs in x]
  loss = loss = sum((yp - yt)**2 for yp, yt in zip(ypred, y))
  loss.backward()
  o.step()
  if i % 10 == 0:
    print("Iteration:", i, "Loss:", loss.data)

    
  
#testing adams
#single
from engine import Value
p = Value(-3.0)
p.grad = 3.0
o = Adam([p])
o.step()
print(o.t)
print(p.data)
print(o.m)
print(o.v)
o.zero_grad()
print(p.grad)

#multi

from engine import Value
p = Value(-3.0)
o = Adam([p])
l = [3.0,-2.0,4.0]
for i in range(len(l)):
  p.grad = l[i]
  o.step()
  print(o.t)
  print(p.data)
  print(o.m)
  print(o.v)
o.zero_grad()

#MLP

from nn import MLP
x = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
y = [1.0, -1.0, -1.0, 1.0]
n = MLP(3,[4,4,1])
o = Adam(n.parameters(),lr = 0.01,beta1 = 0.9,beta2 = 0.999)
l = []
Epochs = 100
for i in range(Epochs):
  yp = [n(xs) for xs in x]
  loss = sum((yps-ys)**2 for yps,ys in zip(yp,y))
  l.append(loss.data)
  o.zero_grad()
  loss.backward()
  o.step()
  if i%10 == 0:
    print(i,loss.data)
  
  