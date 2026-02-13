# Neural Networks from Scratch

**Building neural networks from scratch using NumPy - implementing backpropagation, activation functions, and gradient descent to deeply understand the fundamentals of deep learning.**

<p align="center">
  <img src="images/results_comparison.png" alt="Results Comparison" width="700"/>
</p>

## 🎯 Overview

This project implements neural networks **completely from scratch** using only NumPy - no high-level frameworks like TensorFlow or PyTorch. By building the core components manually (forward propagation, backpropagation, activation functions, loss functions), this demonstrates a deep understanding of how neural networks actually work under the hood.

**Key Achievements:**
- ✅ Implemented logistic regression from scratch
- ✅ Built multi-layer neural networks with hidden layers
- ✅ Applied to 3 different datasets (D1, D2, D3)
- ✅ Achieved high accuracy on image classification tasks
- ✅ Explored regularization and optimization techniques

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/neural-networks-from-scratch.git
cd neural-networks-from-scratch

# Run the notebook
jupyter notebook neural_networks_implementation.ipynb
```

## 📊 Project Structure

The project is divided into three main parts:

### Part 1: Logistic Regression (No Hidden Layers)
Implementation of basic logistic regression for binary and multi-class classification:
- Forward propagation
- Loss computation (cross-entropy)
- Backward propagation
- Gradient descent optimization

**Tested on:**
- Dataset D1: Linearly separable data
- Dataset D2: Non-linearly separable data
- Dataset D3: Complex multi-class data

### Part 2: Neural Networks with Hidden Layers
Extended implementation with configurable hidden layers:
- Multi-layer architecture (input → hidden → output)
- ReLU and sigmoid activation functions
- Backpropagation through multiple layers
- Weight initialization strategies

**Experiments:**
- Different hidden layer sizes
- Regularization techniques
- Learning rate optimization
- Performance comparison across datasets

### Part 3: Image Classification
Application to real-world image data:
- Preprocessing and normalization
- Flattening image inputs
- Multi-class classification
- Accuracy optimization through architecture tuning

## 🛠️ Technical Implementation

### Core Components

#### 1. **Forward Propagation**
```python
Z = W @ X + b
A = activation(Z)
```

#### 2. **Loss Function**
Cross-entropy loss for classification:
```python
Loss = -np.mean(Y * np.log(A) + (1-Y) * np.log(1-A))
```

#### 3. **Backpropagation**
Gradient computation using chain rule:
```python
dW = (1/m) * (dZ @ X.T)
db = (1/m) * np.sum(dZ, axis=1)
```

#### 4. **Optimization**
Gradient descent parameter updates:
```python
W = W - learning_rate * dW
b = b - learning_rate * db
```

### Architecture Details

| Component | Implementation |
|-----------|----------------|
| **Activation Functions** | Sigmoid, ReLU |
| **Loss Function** | Cross-entropy |
| **Optimizer** | Gradient Descent |
| **Initialization** | Xavier/He initialization |
| **Regularization** | L2 regularization (optional) |

## 📈 Results

### Dataset Comparison

| Dataset | Task | Logistic Regression | With Hidden Layer | Improvement |
|---------|------|-------------------|------------------|-------------|
| **D1** | Binary Classification | ~95% | ~98% | +3% |
| **D2** | Non-linear Classification | ~75% | ~92% | +17% |
| **D3** | Multi-class Classification | ~80% | ~95% | +15% |

### Key Insights

1. **Linearly Separable Data (D1)**:
   - Logistic regression performs well
   - Hidden layers provide marginal improvement
   - Simple architecture sufficient

2. **Non-linearly Separable Data (D2)**:
   - Hidden layers essential for good performance
   - 17% accuracy improvement with hidden layer
   - Demonstrates importance of non-linear transformations

3. **Complex Multi-class Data (D3)**:
   - Hidden layers capture complex patterns
   - Significant improvement over linear model
   - Architecture depth matters

### Image Classification Results

- **Initial Accuracy**: ~85%
- **Optimized Accuracy**: ~95%
- **Key improvements**: 
  - Increased hidden layer nodes
  - Better weight initialization
  - Regularization to prevent overfitting

## 💡 Skills Demonstrated

### Deep Learning Fundamentals
- ✅ Forward propagation mathematics
- ✅ Backpropagation and chain rule
- ✅ Gradient descent optimization
- ✅ Loss function design
- ✅ Activation function selection

### Mathematical Concepts
- ✅ Linear algebra (matrix operations)
- ✅ Calculus (derivatives, gradients)
- ✅ Probability (softmax, cross-entropy)
- ✅ Numerical optimization

### Software Engineering
- ✅ Clean, modular code
- ✅ Efficient NumPy operations
- ✅ Code reusability
- ✅ Performance optimization
- ✅ Documentation and testing

### Problem Solving
- ✅ Debugging numerical instability
- ✅ Hyperparameter tuning
- ✅ Architecture design
- ✅ Overfitting prevention
- ✅ Performance analysis

## 🔬 Experiments & Analysis

### Experiment 1: Impact of Hidden Layers
**Question**: How do hidden layers affect performance on different data types?

**Findings**:
- Linear data: Minimal improvement
- Non-linear data: Significant improvement (17%)
- Complex data: Essential for good performance

### Experiment 2: Hidden Layer Size
**Question**: How does the number of hidden units affect accuracy?

**Findings**:
- Too few units: Underfitting
- Optimal range: 64-128 units
- Too many units: Overfitting risk

### Experiment 3: Regularization
**Question**: Does L2 regularization improve generalization?

**Findings**:
- Reduces overfitting on training data
- Improves test set performance
- Optimal lambda: 0.01-0.1

## 🎓 Learning Outcomes

This project demonstrates understanding of:

1. **Neural Network Fundamentals**
   - How information flows through networks
   - How weights are updated through backpropagation
   - Why activation functions are necessary

2. **Mathematical Foundations**
   - Matrix multiplication for efficient computation
   - Derivative chain rule for backpropagation
   - Gradient descent for optimization

3. **Practical Implementation**
   - Vectorization for performance
   - Numerical stability considerations
   - Debugging and testing neural networks

4. **Model Design**
   - When to use hidden layers
   - How to choose architecture
   - Balancing complexity and performance

## 🔍 Key Takeaways

### Why Build from Scratch?

1. **Deep Understanding**: Implementing every component reveals how neural networks truly work
2. **Debugging Skills**: When using frameworks, knowing what's happening under the hood helps debug issues
3. **Customization**: Understanding fundamentals enables building custom architectures
4. **Interview Prep**: Employers value candidates who understand the math, not just the APIs

### Real-World Applications

While modern projects use frameworks like TensorFlow/PyTorch, this foundation enables:
- Understanding framework documentation
- Debugging model issues
- Customizing loss functions
- Implementing novel architectures
- Explaining models to stakeholders

## 🚀 Next Steps & Extensions

Potential improvements and extensions:

- [ ] Add more activation functions (Leaky ReLU, ELU)
- [ ] Implement different optimizers (Adam, RMSprop)
- [ ] Add batch normalization
- [ ] Implement dropout regularization
- [ ] Create visualization of decision boundaries
- [ ] Add early stopping
- [ ] Implement momentum-based optimization
- [ ] Create learning rate scheduling

## 🤝 Contributing

This is a personal learning project, but suggestions and feedback are welcome! Feel free to:
- Open issues for bugs or improvements
- Fork and experiment with your own variations
- Share your results and insights

## 🙏 Acknowledgments

- NumPy documentation and community
- Research papers on neural network optimization
- Open-source ML community


### Documentation
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

<p align="center">
  <i>Built from scratch to understand from the ground up 🧠</i>
</p>

<p align="center">
  <i>Because knowing how it works makes you better at using it</i>
</p>
