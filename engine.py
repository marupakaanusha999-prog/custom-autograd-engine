import math
class Value:
    def __init__(self,data,_children = (),_op = '',label = ''):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda:None
        self.label = label
    def __repr__(self):
        return f"Value(data={self.data})"

        
    def __add__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data+other.data,(self,other),'+')
        
        def _backward():
            self.grad += 1.0*out.grad
            other.grad += 1.0*out.grad
        out._backward = _backward
        return out

        
    def __sub__(self,other):
        return self+(-other)

        
    def __neg__(self):
        return self*(-1)
    def __truediv__(self,other):
        return self * other**-1 
        
    def __pow__(self, other):
        is_variable = isinstance(other, Value)
        other = other if is_variable else Value(other)

        if is_variable and self.data <= 0:
            raise ValueError("Variable exponent requires a positive base")

        out = Value(self.data**other.data, (self, other), '**')

        def _backward():
            if other.data != 0:
                self.grad += (
                    other.data *
                    self.data**(other.data - 1)
                ) * out.grad

            if is_variable:
                other.grad += (
                    math.log(self.data) * out.data
                ) * out.grad

        out._backward = _backward
        return out
        def __truediv__(self,other):
            return self * other**-1
        
    def __mul__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out = Value(self.data*other.data,(self,other),'*')
        
        def _backward():
            self.grad += other.data*out.grad
            other.grad += self.data*out.grad
        out._backward = _backward
        return out

        
    def exp(self):
        x = self.data
        out = Value(math.exp(x),(self,),'exp')
        
        def _backward():
            self.grad += out.data*out.grad
        out._backward = _backward
        return out

        
    def tanh(self):     
        a = self.data
        t = math.tanh(a)
        out = Value(t,(self,),'tanh')
        
        def _backward():
            self.grad += (1-t**2)*out.grad
        out._backward = _backward
        return out
    def __rmul__(self, other):  # Handles: 2 * n
        return self * other

    def __radd__(self, other):  # Handles: 2 + n
        return self + other
        
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        # Reset intermediate gradients
        for node in topo:
            if node._prev:
             node.grad = 0.0

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
            
    def reLU(self):
        x = self.data
        out = Value(x if x>0 else 0,(self,),'ReLU')
        
        def _backward():
            self.grad += (out.data>0)*out.grad
        out._backward = _backward
        return out
