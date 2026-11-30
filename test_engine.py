from engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

d = (a * b + c).relu()

print("Output:", d)            # Should print Value(data=4.0, grad=0.0)
print("Operation:", d._op)     # Should print ReLU
print("Parents:", d._prev)     # Should show the node for (a * b + c)
