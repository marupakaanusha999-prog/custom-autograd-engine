from nn import MLP
from optimizer import SGD
from optimizer import Adam
import pandas as pd
import matplotlib.pyplot as plt
import random
random.seed(42)
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]

ys = [1.0, -1.0, -1.0, 1.0]

n = MLP(3,[4,4,1])
v = MLP(3,[4,4,1])
sgd = SGD(n.parameters(),lr = 0.01)
adam = Adam(v.parameters(),lr = 0.01)
for p1, p2 in zip(n.parameters(), v.parameters()):
    p2.data = p1.data
df = pd.DataFrame({"sgd":[p.data for p in n.parameters()],"Adam":[l.data for l in v.parameters()]})
print(df.head())
assert len(n.parameters()) == len(v.parameters()) == 41

for p1, p2 in zip(n.parameters(), v.parameters()):
    assert p1.data == p2.data
    assert p1 is not p2

print("Parameter verification successful")
l_s,l_a = [],[]
l_s1,l_a1 = [],[]
e = [] 
epochs = 100
for i in range(epochs):
  yp = [n(x) for x in xs]
  losses = sum((ypr-yr)**2 for ypr,yr in zip(yp,ys))
  l_s.append(losses.data)
  sgd.zero_grad()
  losses.backward()
  sgd.step()
  
  if i%10 == 0:
     l_s1.append(l_s[i])
for i in range(epochs):
  yp = [v(x) for x in xs]
  lossesx = sum((ypr-yr)**2 for ypr,yr in zip(yp,ys))
  l_a.append(lossesx.data)
  adam.zero_grad()
  lossesx.backward()
  adam.step()
  
  if i%10 == 0:
    e.append(i)
    l_a1.append(l_a[i])
df1 = pd.DataFrame({"epoch":e,"sgd loss": l_s1,"adam loss":l_a1})
print(df1)

plt.figure(figsize=(9,8))
plt.plot(range(epochs),l_s,marker = 'o',markevery = 10,label = 'SGD')
plt.plot(range(epochs),l_a,marker = 'o',markevery = 10,label = 'Adam')
plt.xlabel("Epochs")
plt.ylabel("training losses")
plt.title("OPTIMISER-CONVERGENCE")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("optimizer_comparison.png", dpi=300)
plt.show()

df1.to_csv("optimizer_results.csv", index=False)
    