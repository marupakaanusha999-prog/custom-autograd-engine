import math
from engine import Value
from nn import MLP
#single gradient check
def numer_gradi(f,x,h = 0.00001):  
    return (f(x+h)-f(x-h))/(2*h)
def f(x):
    return x**2
numer = numer_gradi(f,3.0)

x = Value(3.0)
y = x**2
y.backward()
automatic = x.grad
error = abs(numer - automatic)
print("numerical_gradient : ",numer)
print("automatic_gradient : ",automatic)
print("Absolute_error : ",error)
assert error < 1e-6
print("gradient passed")
#----------------------------------------------------------------------------------------------------------------------------------------------------------------------
# multiple-variable gradient check

def numer_gradi_x(f,x,y =3.0, h = 0.00001):  
    return (f(x+h,y)-f(x-h,y))/(2*h)
def numer_gradi_y(f,y,x = 2.0,h = 0.00001):  
    return (f(x,y+h)-f(x,y-h))/(2*h)
def f(x,y):
    return (x**2)*y +(3*y) 
numer_x= numer_gradi_x(f,2.0)
numer_y = numer_gradi_y(f,3.0)
x = Value(2.0)
y= Value(3.0)
k = (x**2)*y +(3*y) 
k.backward()
automatic_x = x.grad
automatic_y = y.grad
error_x = abs(numer_x- automatic_x)
error_y = abs(numer_y- automatic_y)
print(f(x,y))
print("numerical_gradientx : ",numer_x)
print("automatic_gradientx : ",automatic_x)
print("Absolute_errorx : ",error_x)
print("numerical_gradienty : ",numer_y)
print("automatic_gradienty : ",automatic_y)
print("Absolute_errory : ",error_y)
assert error_x < 1e-6 and error_y < 1e-6
print("gradient passed")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
# generalized gradient check

def numer_gradi(f,nin,h = 0.00001):
    gradient = []
    for i in range(len(nin)):
        pos = nin.copy()
        negi = nin.copy()
        pos[i]+=h
        negi[i]-=h
        g = (f(*pos)-f(*negi))/(2*h)
        gradient.append(g)
            
    return gradient
def f(x,y,z):
    return (x**2)*y + 3*y*z + z**2
val = [2.0,3.0,4.0]
numer = numer_gradi(f,val)

x = Value(2.0)
y = Value(3.0)
z = Value(4.0)
k = (x**2)*y + 3*y*z + z**2
k.backward()
automatic = [x.grad,y.grad,z.grad]

for i in range(len(val)):
    error = abs(numer[i] - automatic[i])
    print("numerical_gradient : ",numer[i])
    print("automatic_gradient : ",automatic[i])
    print("Absolute_error : ",error)
    assert error < 1e-6
print("gradient passed")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
#tanh verification

def numer_gradi(f,x,h = 0.00001):  
    return (f(x+h)-f(x-h))/(2*h)
def f(x):
    return math.tanh(x)
val = [-2,-1,0,1,2]
numer_l = []
for i in range(len(val)):
    numer = numer_gradi(f,val[i])
    numer_l.append(numer)
autox = []

for i in val:
    x = Value(i)
    y = x.tanh()
    y.backward()
    automatic = x.grad
    autox.append(automatic)
for i in range(len(val)):
    error = abs(numer_l[i] - autox[i])
    print("numerical_gradient : ",numer_l[i])
    print("automatic_gradient : ",autox[i])
    print("Absolute_error : ",error)
    assert error < 1e-6
print("gradient passed")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Exponential verification

def numer_gradi(f,x,h = 0.00001):  
    return (f(x+h)-f(x-h))/(2*h)
def f(x):
    return math.exp(x)
val = [-2,-1,0,1,2]
numer_l = []
for i in range(len(val)):
    numer = numer_gradi(f,val[i])
    numer_l.append(numer)
autox = []

for i in val:
    x = Value(i)
    y = x.exp()
    y.backward()
    automatic = x.grad
    autox.append(automatic)
for i in range(len(val)):
    error = abs(numer_l[i] - autox[i])
    print("numerical_gradient : ",numer_l[i])
    print("automatic_gradient : ",autox[i])
    print("Absolute_error : ",error)
    assert error < 1e-6
print("gradient passed")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
#RELU verification

def numer_gradi(f,x,h = 0.00001):  
    return (f(x+h)-f(x-h))/(2*h)
def f(x):
    return max(0,x)
val = [-2,-1,0,1,2]
numer_l=[]
for i in range(len(val)):
    numer = numer_gradi(f,val[i])
    numer_l.append(numer)
autox = []
for i in val:
    x = Value(i)
    k = x.reLU()
    k.backward()
    automatic = x.grad
    autox.append(automatic)
for i in range(len(val)):
    error = abs(numer_l[i] - autox[i])
    print("numerical_gradient : ",numer_l[i])
    print("automatic_gradient : ",autox[i])
    print("Absolute_error : ",error)
    if val[i] == 0:
        assert abs(numer_l[i] - 0.5) < 1e-6
        assert abs(autox[i]) < 1e-6
        print("Expected difference: ReLU is not differentiable at zero")
    else:
        assert error < 1e-6
        print("Gradient passed")

    print("-------------------------")

print("All gradient checks passed")
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Individual Neuron Verification

#math-gard
def numer_gradi(f,nin,h = 0.00001):
    gradient = []
    for i in range(len(nin)):
        pos = nin.copy()
        negi = nin.copy()
        pos[i]+=h
        negi[i]-=h
        g = (f(*pos)-f(*negi))/(2*h)
        gradient.append(g)
            
    return gradient
def f(w1,w2,b ,x1 = 2.0,x2 = -1.0):
    n =  (x1*w1) + (x2*w2) + b
    return math.tanh(n)
val = [0.5,0.8,0.2]
num = numer_gradi(f,val)
#auto-gard
w1 = Value(0.5)
w2 = Value(0.8)
b = Value(0.2)
x1 = 2.0
x2 = -1.0
o = x1*w1+x2*w2 + b
n = o.tanh()
n.backward()
w1_a = w1.grad
w2_a = w2.grad
b_a = b.grad


print("Neuron output:", f(*val))
print("Parameter: w1")
print("Numerical Grad:", num[0])
print("Auto_grad:",w1_a)
print("Parameter: w2")
print("Numerical Grad:", num[1])
print("Auto_grad:",w2_a)
print("Parameter: b")
print("Numerical Grad:", num[2])
print("Auto_grad:",b_a)
assert  abs(w1_a-num[0]) < 1e-6
assert  abs(w2_a-num[1]) < 1e-6
assert  abs(b_a-num[2]) < 1e-6
print("All gradient checks passed")
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# 41 parameter verification

x = [2.0, 3.0, -1.0]
j = MLP(3,[4,4,1])
j(x)
d = j.parameters()
print("PARAMETERS")
print(d)
print("\n")
print("no. of parameters:",len(d))
l = []
for i in range(len(d)):
    l.append(d[i].data)
print("parameter Values: ",l)
n = MLP(3,[4,4,1])
xs = [[2.0,3.0,-1.0],
     [3.0,-1.0,0.5],
     [0.5,1.0,1.0],
     [1.0,1.0,-1.0]]
ys = [1.0,-1.0,-1.0,1.0]
ypred = [n(x) for x in xs]
ypred
loss = sum((yout - ygt)**2 for ygt,yout in zip(ys,ypred))
loss
for ygt,yout in zip(ys,ypred):
    loss = ((yout - ygt)**2)
    print(loss)

print("Total extracted values: ",len(l))

# Forward propagation
ypred = [j(x) for x in xs]

# Calculate total loss
loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

# Reset gradients
for p in j.parameters():
    p.grad = 0.0

# Backward propagation
loss.backward()

# Extract automatic gradients
auto_grad = []

for p in j.parameters():
    auto_grad.append(p.grad)

print("Total loss:", loss.data)
print("Automatic gradients:", auto_grad)
print("Total automatic gradients:", len(auto_grad))

assert len(auto_grad) == 41


def f():
    ypred = [j(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
    return loss.data
#NUmerical gradient check
h = 0.00001
errors = []
for i in range(len(d)):
    # Save original parameter
    original = d[i].data
    
    # Positive perturbation
    d[i].data = original + h
    loss_pos = f()
    
    # Negative perturbation
    d[i].data = original - h
    loss_neg = f()
    
    # Restore original parameter
    d[i].data = original
    
    # Calculate numerical gradient
    numer = (loss_pos - loss_neg) / (2*h)
    
    # Compare gradients
    error = abs(numer - auto_grad[i])
    errors.append(error)
    print("Original parameter:", original)
    print("Positive loss:", loss_pos)
    print("Negative loss:", loss_neg)
    print("Numerical gradient:", numer)
    print("Automatic gradient:", auto_grad[i])
    print("Absolute error:", error)
    
    assert error < 1e-6
    print("Gradient passed")
print("\n========== FINAL RESULTS ==========")
print("Total parameters verified:", len(errors))
print("Maximum absolute error:", max(errors))
print("Mean absolute error:", sum(errors) / len(errors))
print("All 41 gradients passed successfully!")
#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#Reusable gradient checking framework

# 1.auto_gard function
def auto_gradients(f,parameters):
    out = f()
    for p in parameters:
        p.grad = 0.0
    out.backward()
    gradients = []
    for p in parameters:
        gradients.append(p.grad)
    return gradients
#test-case 1
x = Value(2.0)
def f():
    return x**2
gradients = auto_gradients(f,[x])
print(gradients)
#test-case 2
w1 = Value(0.5)
w2 = Value(0.8)
b = Value(0.2)
x1 = 2.0
x2 = -1.0
def f():
    n = x1*w1 + x2*w2 + b
    return n.tanh()
gradients = auto_gradients(f, [w1, w2, b])
print(gradients)
#test-case 3
def f():
    ypred = [j(x) for x in xs]
    loss = sum((yout-ygt)**2 for ygt, yout in zip(ys, ypred))
    return loss

gradients = auto_gradients(f, j.parameters())

print("Automatic gradients:", gradients)
print("Total gradients:", len(gradients))

# 2.NUmerical gradient function
def numerical_gradients(f,parameters,h = 0.00001):
    gradient = []
    for p in parameters:
        original = p.data
        # Positive perturbation
        p.data = original + h
        pos = f().data
        # Negative perturbation
        p.data = original - h
        neg = f().data
        # Restore original parameter
        p.data = original
        # Calculate numerical gradient
        g = (pos - neg) / (2*h)
        gradient.append(g)
    return gradient
#test-case 1
x = Value(3.0)

def f():
    return x**2

numer = numerical_gradients(f, [x])
print(numer)
#test-case 2
w1 = Value(0.5)
w2 = Value(0.8)
b = Value(0.2)
x1 = 2.0
x2 = -1.0
def f():
    n = x1*w1 + x2*w2 + b
    return n.tanh()
numer = numerical_gradients(f, [w1, w2, b])
print(numer)
#test-case 3
def f():
    ypred = [j(x) for x in xs]
    loss = sum((yout-ygt)**2 for ygt, yout in zip(ys, ypred))
    return loss

numer = numerical_gradients(f, j.parameters())

print("Numerical gradients:", numer)
print("Total numerical gradients:", len(numer))

# 3. Gradient check function
def gradient_check(f,parameters,h= 0.00001,tolerence = 1e-6):
    gradient_a = auto_gradients(f, parameters)
    gradient_n = numerical_gradients(f, parameters, h)
    
    errors = []
    passed = 0
    failed = 0

    # Compare gradients
    for i in range(len(parameters)):

        error = abs(gradient_n[i] - gradient_a[i])
        errors.append(error)

        if error <= tolerence:
            passed += 1
        else:
            failed += 1
            print("Failed parameter:", i + 1)
            print("Numerical gradient:", gradient_n[i])
            print("Automatic gradient:", gradient_a[i])
            print("Absolute error:", error)

    # Calculate statistics
    max_error = max(errors)
    mean_error = sum(errors) / len(errors)

    # Generate report
    print("========== GRADIENT CHECK REPORT ==========")
    print("Total parameters:", len(parameters))
    print("Passed:", passed)
    print("Failed:", failed)
    print("Maximum absolute error:", max_error)
    print("Mean absolute error:", mean_error)
    print("Tolerance:", tolerence)
    print("Status:", "PASSED" if failed == 0 else "FAILED")
    print("===========================================")

    return failed == 0
#test-case 1
x = Value(3.0)
def f():
    return x**2
gradient_check(f, [x])
#test-case 2
w1 = Value(0.5)
w2 = Value(0.8)
b = Value(0.2)
x1 = 2.0
x2 = -1.0
def f():
    n = x1*w1 + x2*w2 + b
    return n.tanh()
gradient_check(f, [w1, w2, b])
#test-case 3
def f():
    ypred = [j(x) for x in xs]
    loss = sum((yout-ygt)**2 for ygt, yout in zip(ys, ypred))
    return loss
gradient_check(f, j.parameters())