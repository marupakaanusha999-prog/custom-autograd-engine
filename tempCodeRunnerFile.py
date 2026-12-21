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
