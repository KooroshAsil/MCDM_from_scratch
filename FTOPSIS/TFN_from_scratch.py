"""Important Note: The arithmetic operators implemented here 
(+, -, *, /, **  and reciprocal()) are component-wise approximations
used for computational convenience NOT exact Zadeh extension-principle / interval-arithmetic results.
"""


import numpy as np
import matplotlib.pyplot as plt


class TriangularFuzzyNumber:
    def __init__(self, l, m, u):
        self.l = np.array(l)
        self.m = np.array(m)
        self.u = np.array(u)
        if self.is_valid():
            self.a = np.array([l, m, u])
        else:
            raise ValueError("Invalid Fuzzy number!")
        if np.all(self.a >0):
            self.well_defined = True
        else:
            self.well_defined = False

    def membership_function(self, x):
        if self.l == self.m == self.u:
            return 1.0 if x == self.m else 0.0
        if x < self.l or x > self.u:
            return 0.0
        if x == self.m:
            return 1.0
        if x < self.m:
            return (x - self.l) / (self.m - self.l)
        
        return (self.u - x) / (self.u - self.m)

    def plot(self):
        x = np.linspace(self.l - 0.5, self.u + 0.5, 500)
        y = np.array([self.membership_function(xi) for xi in x])
        plt.figure(figsize=(8, 5))
        plt.plot(x, y, linewidth=2, label="Membership function")
        plt.scatter(
            [self.l, self.m, self.u],
            [0, 1, 0],
            zorder=3,
            s=60
        )
        plt.annotate(f"l = {self.l}", (self.l, 0),
                     xytext=(0, -25), textcoords="offset points",
                     ha="center")
        plt.annotate(f"m = {self.m}", (self.m, 1),
                     xytext=(0, 10), textcoords="offset points",
                     ha="center")
        plt.annotate(f"u = {self.u}", (self.u, 0),
                     xytext=(0, -25), textcoords="offset points",
                     ha="center")
        plt.xlabel("x")
        plt.ylabel("Membership degree")
        plt.title("Triangular Fuzzy Number")
        plt.ylim(-0.1, 1.15)
        plt.xlim(self.l - 0.5, self.u + 0.5)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.show()
        
    def is_valid(self):
        return bool(self.l <= self.m <= self.u)

    def width(self):
        return (self.u - self.l)

    def alpha_cut(self, alpha):
        if alpha <0 or alpha > 1:
            raise ValueError("invalid alpha, 0<= alpha <= 1")
        return np.array([float(self.l+alpha*(self.m-self.l)), float(self.u-alpha*(self.u-self.m))])

    def centroid(self):
        return (np.sum(self.a)/3)
    
    def reciprocal(self):
        if self.well_defined:
            return TriangularFuzzyNumber(1/self.u, 1/self.m, 1/self.l)
        else:
            raise ZeroDivisionError("the number has 0 component, not well-defined.")

    def __repr__(self):
        return f"TFN({self.l}, {self.m}, {self.u})"

    def __add__(self, other):
        return TriangularFuzzyNumber(self.l+other.l, self.m+other.m, self.u+other.u)

    def __mul__(self, other):
        return TriangularFuzzyNumber(self.l*other.l, self.m*other.m, self.u*other.u)

    def __truediv__(self, other):
        other_inverse = other.reciprocal()
        return self*other_inverse

    def __pow__(self, power):
        p = np.power(self.a, power)
        return TriangularFuzzyNumber(p[0], p[1],p[2])
    
    def __sub__(self, other):
        return TriangularFuzzyNumber(self.l - other.u, self.m - other.m, self.u - other.l)
    
    def __rmul__(self, other):
        if other<0: 
            return TriangularFuzzyNumber(self.u*other, self.m*other, self.l*other)
        else:
            return TriangularFuzzyNumber(self.l*other, self.m*other, self.u*other)
    