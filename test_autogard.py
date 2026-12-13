from engine import Value
import unittest
from nn import MLP
from gradient_check import gradient_check
import random
class TestAutogard(unittest.TestCase):
    def test_add(self):
        x1 = Value(2.0,label = 'x1')
        x2 = Value(0.0,label = 'x2')
        x = x1+x2;x.label = 'x'
        x.backward()
        self.assertAlmostEqual(x1.grad,1.0)
        self.assertAlmostEqual(x2.grad,1.0)
        self.assertAlmostEqual(x.data,2.0)
    def test_mul(self):
        x1 = Value(3.0,label = 'x1')
        x2 = Value(-2.0,label = 'x2')
        x = x1*x2;x.label = 'x'
        x.backward()
        self.assertAlmostEqual(x1.grad,-2.0)
        self.assertAlmostEqual(x2.grad,3.0)
        self.assertAlmostEqual(x.data,-6.0)
    def test_sub(self):
          x1 = Value(5.0,label = 'x1')
          x2 = Value(3.0,label = 'x2')
          x = x1-x2;x.label = 'x'
          x.backward()
          self.assertAlmostEqual(x1.grad,1.0)
          self.assertAlmostEqual(x2.grad,-1.0)
          self.assertAlmostEqual(x.data,2.0)
    def test_div(self):
          x1 = Value(10.0,label = 'x1')
          x2 = Value(2.0,label = 'x2')
          x = x1/x2;x.label = 'x'
          x.backward()
          self.assertAlmostEqual(x1.grad,0.5)
          self.assertAlmostEqual(x2.grad,-2.5)
          self.assertAlmostEqual(x.data,5.0)
    def test_pow(self):
          x1 = Value(2.0,label = 'x1')
          x2 = Value(3.0,label = 'x2')
          x = x1**x2;x.label = 'x'
          x.backward()
          self.assertAlmostEqual(x1.grad,12.0)
          self.assertAlmostEqual(x2.grad,5.545177444479562)
          self.assertAlmostEqual(x.data,8.0)
    def test_tanh(self):
          x1 = Value(0.5,label = 'x1')
          x = x1.tanh();x.label = 'x'
          x.backward()
          self.assertAlmostEqual(x1.grad,0.7864477329659274)
          self.assertAlmostEqual(x.data,0.46211715726000974)
    def test_exp(self):
          x1 = Value(1.0,label = 'x1')
          x = x1.exp();x.label = 'x'
          x.backward()
          self.assertAlmostEqual(x1.grad,2.718281828459045)
          self.assertAlmostEqual(x.data,2.718281828459045)  
    def test_relu(self):
          x1 = Value(-1.0,label = 'x1')
          x = x1.reLU();x.label = 'x'
          x.backward()
          self.assertAlmostEqual(x1.grad,0.0)
          self.assertAlmostEqual(x.data,0.0)
    def test_gradient_accumulation(self):
          a = Value(3.0,label = 'x1')
          b = Value(4.0,label = 'x2')
          c = a*b;c.label = 'c'
          d = a+b;d.label = 'd'
          L = c+d;L.label = 'L'
          L.backward()
          self.assertAlmostEqual(a.grad,5.0)
          self.assertAlmostEqual(b.grad,4.0)
          self.assertAlmostEqual(c.grad,1.0)
          self.assertAlmostEqual(c.data,12.0)
          self.assertAlmostEqual(d.data,7.0)
          self.assertAlmostEqual(L.data,19.0)
    def test_repeated_variable_usage(self):
          a = Value(3.0,label = 'a')
          b = a*a+a;b.label = 'b'
          b.backward()
          self.assertAlmostEqual(a.grad,7.0)
          self.assertAlmostEqual(b.grad,1.0)
          self.assertAlmostEqual(b.data,12.0)
    def test_complex_expression(self):
          a = Value(2.0,label = 'a')
          b = Value(3.0,label = 'b')
          c = Value(4.0,label = 'c')
          d = a*b;d.label = 'd'
          e = d+c;e.label = 'e'
          f = e**2;f.label = 'f'
          L = f+a;L.label = 'L'
          L.backward()
          self.assertAlmostEqual(a.grad,61.0)
          self.assertAlmostEqual(b.grad,40.0)
          self.assertAlmostEqual(c.grad,20.0)
          self.assertAlmostEqual(d.grad,20.0)
          self.assertAlmostEqual(e.grad,20.0)
          self.assertAlmostEqual(f.grad,1.0)
          self.assertAlmostEqual(L.data,102.0)
          self.assertAlmostEqual(f.data,100.0)
          self.assertAlmostEqual(d.data,6.0)
          self.assertAlmostEqual(e.data,10.0)
          self.assertAlmostEqual(a.data,2.0)
          self.assertAlmostEqual(b.data,3.0)
          self.assertAlmostEqual(c.data,4.0)
    def test_mlp_gradients(self):
          random.seed(42)
          n = MLP(3,[4,4,1])
          params = n.parameters()
          self.assertEqual(len(params), 41)
    def test_division_by_zero(self):
          x1 = Value(1.0,label = 'x1')
          x2 = Value(0.0,label = 'x2')
          with self.assertRaises(ZeroDivisionError):
              x = x1/x2
    def test_negative_base(self):
          x = Value(-3.0,label = 'x')
          y = x**2
          y.backward()
          self.assertAlmostEqual(y.data,9.0)
          self.assertAlmostEqual(x.grad,-6.0)
    def test_zero_base(self):
          x = Value(0.0,label = 'x')
          y = x**2
          y.backward()
          self.assertAlmostEqual(y.data,0.0)
          self.assertAlmostEqual(x.grad,0.0)
    def test_zero_exponent(self):
          x = Value(3.0,label = 'x')
          y = x**0
          y.backward()
          self.assertAlmostEqual(y.data,1.0)
          self.assertAlmostEqual(x.grad,0.0)
    def test_invalid_variable_exponent(self):
          x = Value(-2.0,label = 'x')
          y = Value(3.0,label = 'y')
          with self.assertRaises(ValueError):
              x**y
    def test_tanh_large_positive(self):
          x = Value(1000.0,label = 'x')
          y = x.tanh()
          y.backward()
          self.assertAlmostEqual(y.data,1.0)
          self.assertAlmostEqual(x.data,1000.0)
          self.assertAlmostEqual(y.grad,1.0)
          self.assertAlmostEqual(x.grad,0.0)
    def test_tanh_large_negative(self):
          x = Value(-1000.0,label = 'x')
          y = x.tanh()
          y.backward()
          self.assertAlmostEqual(y.data,-1.0)
          self.assertAlmostEqual(x.data,-1000.0)
          self.assertAlmostEqual(y.grad,1.0)
          self.assertAlmostEqual(x.grad,0.0)
    def test_tanh_zero(self):
            x = Value(0.0,label = 'x')
            y = x.tanh()
            y.backward()
            self.assertAlmostEqual(y.data,0.0)
            self.assertAlmostEqual(x.data,0.0)
            self.assertAlmostEqual(y.grad,1.0)
            self.assertAlmostEqual(x.grad,1.0)
    def test_tanh_small_input(self):
                x = Value(0.00001,label = 'x')
                y = x.tanh()
                y.backward()
                self.assertAlmostEqual(y.data,0.000009999999666666667)
                self.assertAlmostEqual(x.data,0.00001)
                self.assertAlmostEqual(y.grad,0.999999999999)
                self.assertAlmostEqual(x.grad,1.0)
    def test_tanh_small_input(self):
                  x = Value(0.00001,label = 'x')
                  y = x.tanh()
                  y.backward()
                  self.assertAlmostEqual(y.data,0.000009999999666666667)
                  self.assertAlmostEqual(x.data,0.00001)
                  self.assertAlmostEqual(y.grad,0.999999999999)
                  self.assertAlmostEqual(x.grad,1.0)
    def test_relu_zero(self):
          x = Value(0.0,label = 'x')
          y = x.reLU()
          y.backward()
          self.assertAlmostEqual(y.data,0.0)
          self.assertAlmostEqual(x.data,0.0)          
          self.assertAlmostEqual(y.grad,1.0)
          self.assertAlmostEqual(x.grad,0.0)
    def test_relu_positive(self):
          x = Value(5.0,label = 'x')
          y = x.reLU()
          y.backward()
          self.assertAlmostEqual(y.data,5.0)
          self.assertAlmostEqual(x.data,5.0)          
          self.assertAlmostEqual(y.grad,1.0)
          self.assertAlmostEqual(x.grad,1.0)
    def test_repeated_backward(self):
          x = Value(2.0,label = 'x')
          y = x*x
          z = y+2
          z.backward()
          z.backward()  # Call backward again to test gradient accumulation
          self.assertAlmostEqual(y.data,4.0)
          self.assertAlmostEqual(x.data,2.0)          
          self.assertAlmostEqual(y.grad,1.0)
          self.assertAlmostEqual(x.grad,8.0)
          self.assertAlmostEqual(z.data,6.0)
          self.assertAlmostEqual(z.grad,1.0)
          
          
              
    