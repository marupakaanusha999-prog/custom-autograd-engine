from engine import Value
from visualization import draw_dot

a = Value(2.0,label = 'a')
b = Value(-3.0,label = 'b')
c = Value(10.0,label = 'c')
e = a*b; e.label = 'e'
d = e+c;d.label = 'd'
f = Value(2.0,label = 'f')
L = d*f;L.label = 'L'
print("Final output: ", L)

print("Output:", d)            # Should print Value(data=4.0, grad=0.0)
print("Operation:", d._op)     # Should print ReLU
print("Parents:", d._prev)     # Should show the node for (a * b + c)
draw_dot(L).render("computational_graph", view=True)