# Base-stock policy with an unknown demand

A shop orders at the start of each period. It pays for each unit, for the stock that it keeps, and for the demand that must wait. The law of the demand is not known: the shop has a belief about it and corrects this belief with Bayes' rule after each demand.

The optimal policy is simple in form. It orders up to a level $S$, and $S$ depends only on the current belief. This was proved in [1] for a general demand and a general belief, with an equation for the derivative of the value function. This repository solves that equation in two cases and simulates the inventory.

![The iterates that give the level, and the level during the learning](figure.png)

Left: the functions $U_1^k$, which take $k$ periods into account, and their limit. The zero of the limit gives the first level. Right: the level during 120 periods, for two first beliefs. The bands contain 90 percent of 20,000 paths. Both go to the level of a shop that knows the demand.

## The model

The inventory follows $x_{n+1}=x_n+v_n-D_n$, where $v_n$ is the order and $D_n$ the demand. The cost to minimise is

```math
E\sum_{n\ge1}\alpha^{n-1}\left[h\,x_n^{+}+p\,x_n^{-}+c\,v_n\right],
```

with $\alpha=0.9$, $c=10$, $h=1$ and $p=4$. We write $K=c(1-\alpha)+\alpha h$ and $P=\alpha(h+p)$. When the demand is known, $S$ is the solution of $P(D>S)=K/P$.

## Case 1: exponential demand with an unknown rate

The demand has density $\xi e^{-\xi z}$ and the belief about $\xi$ is a gamma law with shape $a$ and rate $\lambda$. After a demand $z$ they become $a+1$ and $\lambda+z$. The level is $S=\lambda L(a)$, where $L(a)$ is the zero of

```math
U_a(x)=\left(K-\frac{P}{(1+x)^a}+\alpha a\int_0^x U_{a+1}\!\left(\frac{x-z}{1+z}\right)\frac{dz}{(1+z)^{a+1}}\right)^{+}.
```

With $x=e^t-1$ and $V_a(t)=U_a(e^t-1)$ the integral is a convolution with an exponential law:

```math
V_a(t)=\left(K-Pe^{-at}+\alpha\int_0^t V_{a+1}(t-s)\,a\,e^{-as}\,ds\right)^{+}.
```

It is computed from one point to the next, exactly for a function that is linear between two points, and backward from a large value of $a$.

| $a$ | Optimal $L(a)$ | Level of the myopic policy |
|---:|---:|---:|
| 1 | 1.085281 | 1.368421 |
| 2 | 0.499715 | 0.538968 |
| 3 | 0.320831 | 0.332968 |
| 4 | 0.235334 | 0.240551 |
| 5 | 0.185511 | 0.188206 |
| 10 | 0.089709 | 0.090049 |

The myopic policy uses the current belief as if it would not change. The optimal level is always lower: an order that is too large cannot be taken back after the shop has learned that the demand is small.

![One path of the inventory, and the belief](simulation.png)

Left: thirty periods for a true mean demand of 4 and the first belief $\lambda=10$, $a=1$. Right: the belief about the rate at four moments.

## Case 2: a low or a high demand

The demand is exponential with mean 1/2 or 1, and the shop does not know which. The belief is $\beta$, the probability of the low demand divided by that of the high demand. On the lines where $\log\beta-x$ is constant the equation is again a convolution.

<p align="center"><img src="surface.png" width="560" alt="Derivative of the value function for all inventories and beliefs, and the base-stock level"></p>

The derivative of the value function is zero up to the base-stock level, the red curve, and positive beyond it. When the low demand becomes certain the level goes from 0.8622 to 0.4311.

| $\beta$ | 1/4 | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|---:|
| $S(\beta)$ | 0.747915 | 0.601683 | 0.535886 | 0.506624 | 0.490119 |

## The values printed in the paper

The paper [1] gives numerical examples with the same data. Its values are kept here as printed, next to those of this program.

Exponential demand (section 7 of the paper):

| $a$ | 1 | 2 | 3 | 4 | 5 |
|:---|---:|---:|---:|---:|---:|
| $L(a)$ printed in the paper | 2.316 | 0.778 | 0.493 | 0.351 | 0.272 |
| $L(a)$ from this program | 1.085 | 0.500 | 0.321 | 0.235 | 0.186 |

Two possible demands (Table 6 of the paper):

| $\beta$ | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|
| $S(\beta)$ printed in the paper | 0.6009 | 0.5350 | 0.5057 | 0.4900 |
| $S(\beta)$ from this program | 0.6017 | 0.5359 | 0.5066 | 0.4901 |

In the case of two demands the values agree to 0.001. In the exponential case the levels of this program are lower than the printed ones. The proofs in the paper do not use these numbers.

Table 1 of the paper follows the inventory for five demands, from the first belief $\lambda=3$, $a=1$. With the printed values of $L$ the program gives the levels and the inventories of that table, up to rounding.

| Period | 1 | 2 | 3 | 4 | 5 |
|:---|---:|---:|---:|---:|---:|
| Demand | 6.418 | 0.409 | 0.458 | 3.895 | 5.542 |
| Level, with $L$ printed in the paper | 6.948 | 7.327 | 4.845 | 3.610 | 3.857 |
| Inventory at the start | 0 | 0.530 | 6.918 | 6.460 | 2.565 |
| Level, with $L$ from this program | 3.256 | 4.706 | 3.153 | 2.420 | 2.631 |
| Inventory at the start | 0 | −3.162 | 4.297 | 3.839 | −0.056 |

## Checks

1. For $k=1$, 2 and 3 the zeros of $U_1^k$ are also computed from the first formula, with adaptive integration and no change of variable. They are 1.368421, 1.192911 and 1.131714 by both methods.
2. With the rate drawn from the first belief, $a=3$ and $\lambda=12$, the mean cost of 200,000 paths grows by 0.38 when all the levels are 10 percent lower and by 0.36 when they are 10 percent higher, with standard errors below 0.01.
3. After 200 periods the mean level is 3.45, 3.46 and 3.48 for the first beliefs $\lambda=3$, 5 and 10. For a known demand it is 3.4489.

## Files

| File | Contents |
|:---|:---|
| `base_stock.py` | the two cases, the simulation, the checks and the values printed in the paper |
| `figure.py` | draws the three figures |

## How to run

```
pip install numpy scipy matplotlib
python base_stock.py
python figure.py
```

## References

1. A. Bensoussan, S. P. Sethi, A. Thiam and J. Turi, *Optimality of Base-Stock Policy Under Unknown General Demand Distributions: New Methods, New Results, and Computations*, Production and Operations Management 34 (2025), no. 11, 3701-3722. [doi:10.1177/10591478251345135](https://doi.org/10.1177/10591478251345135)
2. H. Scarf, *Bayes Solutions of the Statistical Inventory Problem*, Annals of Mathematical Statistics 30 (1959), 490-508.

## Author

Abdoulaye Thiam, Department of Mathematics, Allen University, Columbia, South Carolina, USA. [ORCID 0009-0009-0731-0718](https://orcid.org/0009-0009-0731-0718)
