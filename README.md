# Scientific Machine Learning — HSLM

This repository contains Jupyter notebooks that implement and explore the core methods of **scientific machine learning (SciML)** — an area that combines classical physics and engineering knowledge with modern machine learning to build smarter, more data-efficient models.

The work progresses from fundamentals (Python, numerical simulation, automatic differentiation) through data-driven system identification (SINDy), to neural network-based surrogate models and operator learning. A central theme throughout is the **incorporation of physical laws directly into the learning process** — for example via Physics-Informed Neural Networks (PINNs) — so that models respect known governing equations rather than fitting data blindly.

The methods covered are applicable to problems in **fluid mechanics, structural dynamics, heat transfer, and any domain where a differential equation governs the system behaviour but measurements are scarce or noisy**.

---

## Contents

### 00 — Python Fundamentals
**`00_python_fundamentals/ex0.ipynb`**  
Warm-up exercises: functions, OOP, and basic algorithmic thinking (geometry classes, Fibonacci sequence).

---

### 01 — Dynamical Systems Introduction
**`01_dynamical_systems_intro/ex1.ipynb`**  
Numerical simulation of the **Duffing oscillator** using `scipy.integrate.solve_ivp`. Covers the ODE formulation, time integration, and phase-space visualisation of a nonlinear mechanical system.

---

### 02 — SINDy: System Identification from Clean Data
**`02_sindy_system_identification/ex2.ipynb`**  
Introduction to **Sparse Identification of Nonlinear Dynamics (SINDy)** using [PySINDy](https://pysindy.readthedocs.io/).  
- Identification of a damped linear oscillator from clean and noisy trajectory data  
- Polynomial feature libraries (degree 1 and 2)  
- STLSQ (Sequentially Thresholded Least Squares) optimiser  
- Effect of noise on recovered coefficients

---

### 03 — SINDy: Lorenz System & Noisy Measurements
**`03_sindy_lorenz_noisy_data/ex3.ipynb`**  
Applying SINDy to the chaotic **Lorenz system** under realistic measurement noise.  
- Numerical gradient estimation vs. Savitzky-Golay derivative filtering  
- Threshold sensitivity analysis (MSE and coefficient sparsity vs. λ)  
- Comparison of identified models before and after denoising

---

### 04 — PyTorch Introduction
**`04_pytorch_introduction/ex4.ipynb`**  
First steps with **PyTorch**: tensors, `autograd`, and building feedforward networks with `nn.Module`.  
- Tensor operations and GPU/CPU device handling  
- Custom `nn.Module` with fully connected layers  
- Manual forward passes and loss computation

---

### 05 — Automatic Differentiation & Backpropagation
**`05_autodiff_backpropagation/ex5.ipynb`**  
Deep dive into **automatic differentiation** and the training loop.  
- Analytical vs. PyTorch gradient verification for a 3-layer network  
- Gradient landscape visualisation over weight space  
- Mini-batch gradient descent training loop with `Adam` optimiser  
- Train/validation split and loss curves

---

### 06 — Physics-Informed Neural Networks (PINNs)
**`06_pinn_harmonic_oscillator/ex.ipynb`**  
Implementing **PINNs** for solving ODEs and PDEs without labelled interior data.  
- FCN (fully connected network) baseline trained on measurement data  
- PINN trained with physics residual loss for the **damped harmonic oscillator**  
- Extension to the **1D heat equation** with collocation-point sampling  
- Comparison of data loss vs. physics loss weighting (λ-parameter study)

---

### 07 — Neural Flow Maps for the Duffing Oscillator
**`07_neural_flow_maps_duffing/ex7.ipynb`**  
Learning **discrete-time flow maps** and **vector fields** of a forced nonlinear oscillator.  
- Data generation via numerical integration of the Duffing ODE  
- **Flow map model**: predicts next state `q(t+Δt)` from current state `q(t)` and forcing  
- **Vector field model**: predicts time derivatives `[dq/dt, dp/dt]` from state  
- Autoregressive rollout and comparison with ground-truth trajectory  
- R² evaluation metric for model accuracy

---

### 08 — Numerical PDE Solving: Heat Equation
**`08_pde_heat_equation_numerical/ex8.ipynb`**  
Classical finite-difference approach to the **1D heat equation**.  
- Gaussian initial condition (temperature profile)  
- Explicit time-stepping scheme  
- 3D surface visualisation of the spatiotemporal solution `u(x, t)`

---

### 09 — Fourier Neural Operator (FNO)
**`09_fourier_neural_operator/ex9.ipynb`**  
Learning the **solution operator of the 1D wave equation** using a Fourier Neural Operator.  
- Finite-difference solver generates training data: sinusoidal initial conditions with random frequency and amplitude  
- **FNO architecture**: lift → `depth` Fourier layers (frequency-domain filter + local FC residual) → project  
- Operator maps the initial condition `u(x, 0)` directly to the solution at a fixed future time `u(x, t=1.2)`  
- CFL stability check enforced during discretisation  
- Training/test split, loss curves (log scale), prediction vs. ground truth visualisation

---

### 10 — Deep Operator Networks (DeepONet)
**`10_deep_operator_networks/ex10.ipynb`**  
Learning **operators** (function-to-function maps) with the **DeepONet** architecture.  
- Operator: maps a time-varying forcing signal `F(t)` to the system response `x(t)` of a Duffing oscillator  
- Branch network encodes the input function at discrete sensor locations  
- Trunk network encodes the output query points  
- Dataset generation with randomised forcing frequencies and amplitudes  
- Training, validation loss, and rollout evaluation

---

### 11 — Graph Neural Networks for the Heat Equation
**`11_graph_neural_networks_heat/ha11.ipynb`**  
Solving the **2D heat equation** with a **Graph Convolutional Network (GCN)**.  
- Mesh represented as a graph (nodes = spatial points, edges = neighbourhood connectivity)  
- GCN architecture with message passing for spatial coupling  
- Time-stepping via learned node-level updates  
- Evaluation: prediction vs. ground truth temperature field, 3D visualisation

---

### 12 — Final Assignment: PINN for the 1D Heat Equation
**`12_final_pinn_heat_equation/abgabefinale.ipynb`**  
End-to-end PINN for **simultaneous state estimation and parameter identification** of the heat equation `∂u/∂t = κ ∂²u/∂x²`.  
- `κ` (thermal diffusivity) treated as a **learnable parameter** inside the network  
- Combined data loss + physics residual loss with collocation points  
- Two-phase training: **Adam** (15 000 epochs) followed by **L-BFGS** fine-tuning  
- Model exported as a **TorchScript** checkpoint for inference  
- Evaluation on synthetic dataset: MSE, MAE, R², and error histogram

---

## Stack

| Library | Role |
|---------|------|
| PyTorch | Neural network training, automatic differentiation |
| PySINDy | Sparse system identification |
| NumPy / SciPy | Numerical integration, signal filtering |
| Matplotlib / Pandas | Visualisation and data handling |

Python 3.12

---

## Repository structure

```
HSLM/
├── 00_python_fundamentals/
├── 01_dynamical_systems_intro/
├── 02_sindy_system_identification/
├── 03_sindy_lorenz_noisy_data/
├── 04_pytorch_introduction/
├── 05_autodiff_backpropagation/
├── 06_pinn_harmonic_oscillator/
├── 07_neural_flow_maps_duffing/
├── 08_pde_heat_equation_numerical/
├── 09_fourier_neural_operator/
├── 10_deep_operator_networks/
├── 11_graph_neural_networks_heat/
└── 12_final_pinn_heat_equation/
```

