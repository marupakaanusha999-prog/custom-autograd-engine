from nn import MLP
from visualization import draw_dot
n = MLP(3,[4,4,1])
xs = [[2.0,3.0,-1.0],
     [3.0,-1.0,0.5],
     [0.5,1.0,1.0],
     [1.0,1.0,-1.0]]
ys = [1.0,-1.0,-1.0,1.0]
ypred = [n(x) for x in xs]
ypred
ypred = [n(x) for x in xs]
loss = sum((yout - ygt)**2 for ygt,yout in zip(ys,ypred))
print("before training:")
print(loss)

for k in range(100):
    ypred = [n(x) for x in xs]#forward pass
    loss = sum((yout - ygt)**2 for ygt,yout in zip(ys,ypred))
    for p in n.parameters(): #backward pass
        p.grad = 0.0
    loss.backward()           
    for p in n.parameters(): #update
        
        p.data += -0.01*p.grad
    print(k,loss.data)
print(ypred)
print(loss)
print("\nFinal predictions:")

for x, y in zip(xs, ys):
    print(f"Target: {y}, Predicted: {n(x).data:.4f}")