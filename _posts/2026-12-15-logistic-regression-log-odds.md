---
title: "Logistic regression: from log odds to a learned boundary"
description: "Chapter 6 of Statistical Learning Methods, explained through the sigmoid, maximum likelihood, and matching NumPy and PyTorch implementations."
categories: [Machine Learning, Statistics]
tags: [logistic-regression, maximum-likelihood, numpy, pytorch]
math: true
toc: false
---

Chapter 6 of Hang Li’s Statistical Learning Methods, 2nd edition, begins logistic regression with a simple but powerful change of coordinates: a linear score becomes a probability after passing through the logistic function. The same score also turns out to be the log odds of the positive class.

This post follows that path from model definition to parameter learning, then runs the NumPy and PyTorch implementations side by side. The two versions use the basic implementations from my logistic regression code, with the same data, initialization, batch updates, and example.

## One score, two interpretations

For an input with features $x \in \mathbb{R}^d$, logistic regression first computes a linear score

$$
z = w^\top x + b.
$$

It then maps that score into a probability with the sigmoid, also called the logistic function:

$$
P(y=1\mid x) = \sigma(z)
= \frac{1}{1+\exp(-z)}, \qquad
P(y=0\mid x)=1-\sigma(z).
$$

Rearranging gives the model’s odds and log odds:

$$
\frac{P(y=1\mid x)}{P(y=0\mid x)} = \exp(z),
\qquad
\log\frac{P(y=1\mid x)}{P(y=0\mid x)} = w^\top x+b.
$$

That is the defining connection in Chapter 6. The model is linear in **log odds**, while the probabilities remain between zero and one.

At a probability threshold of $0.5$, the decision boundary is where $z=0$. In two dimensions, that is a line. Moving across it changes which class has the larger predicted probability. Moving farther in the direction normal to the boundary increases $|z|$ and pushes the probability toward 0 or 1.

![The left panel shows a learned probability boundary over overlapping synthetic classes, with separate training and held-out points. The right panel shows the sigmoid mapping a linear score of zero to probability 0.5.](/blog/assets/img/logistic-regression-log-odds.png)

## Learning the weights from labeled examples

For each training example $(x_i,y_i)$, where $y_i\in\{0,1\}$, the model assigns probability $p_i=\sigma(w^\top x_i+b)$ to class 1. Assuming examples are independent, the likelihood of all labels is

$$
L(w,b) = \prod_{i=1}^{n} p_i^{y_i}(1-p_i)^{1-y_i}.
$$

Maximizing this likelihood is equivalent to maximizing its logarithm. In practice, the code minimizes the negative average log-likelihood, also known as binary cross-entropy:

$$
J(w,b)
= -\frac{1}{n}\sum_{i=1}^{n}
\left[y_i\log p_i + (1-y_i)\log(1-p_i)\right].
$$

Differentiating through the sigmoid simplifies the error for each example to $p_i-y_i$. The batch gradients are

$$
\nabla_w J = \frac{1}{n}X^\top(p-y),
\qquad
\frac{\partial J}{\partial b}
= \frac{1}{n}\sum_{i=1}^{n}(p_i-y_i).
$$

Each update moves the parameters opposite these gradients. If the model assigns too little probability to a positive example, its error contributes a negative term that raises the corresponding score on the next update. Negative examples push in the other direction.

The Chapter 6 discussion also covers multinomial logistic regression and maximum entropy models. The implementations here focus on the binary logistic regression model and batch gradient descent.

## A small reproducible experiment

The data contains two overlapping Gaussian clouds. We reserve 80 of the 400 examples as a held-out set. Both scripts use the same random seed and create the same split. The overlap gives the model an honest probability boundary instead of a perfectly separating line.

The source model initializes weights and bias to zero. Its PyTorch version computes the same batch gradients manually, so the two versions are directly comparable. Save each block under its filename and run it with the command below the block.

### NumPy implementation

```python
"""
LogisticRegressionBasic.py
Very basic Logistic Regression from scratch using pure NumPy.

Features:
- Binary classification
- Gradient descent optimization
- Sigmoid activation
- Clean, modular, minimal API: fit / predict / predict_proba / score

Shape convention: n = n_samples, d = n_features
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid. z: (...,) -> (...,) same shape."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegressionBasic:
    """
    Basic Logistic Regression trained with batch gradient descent.

    Parameters
    ----------
    lr : float, learning rate
    n_iters : int, number of gradient descent steps
    fit_intercept : bool, whether to learn bias term
    verbose : bool, print loss during training

    Attributes
    ----------
    weights_ : np.ndarray, shape (d,)
    bias_ : float, scalar
    loss_history_ : list[float]
    """

    def __init__(
        self,
        lr: float = 0.1,
        n_iters: int = 1000,
        fit_intercept: bool = True,
        verbose: bool = False,
    ):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.verbose = verbose

        self.weights_: np.ndarray | None = None  # (d,)
        self.bias_: float = 0.0                  # scalar
        self.loss_history_: list[float] = []

    # -- core helpers --

    def _init_params(self, n_features: int) -> None:
        """Init weights (d,) and bias (scalar) to zeros. n_features = d."""
        self.weights_ = np.zeros(n_features)  # (d,)
        self.bias_ = 0.0                      # scalar
        self.loss_history_ = []

    @staticmethod
    def _loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Binary cross-entropy loss. y_true: (n,), y_prob: (n,) -> scalar."""
        eps = 1e-15
        y_prob = np.clip(y_prob, eps, 1 - eps)  # (n,)
        return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

    # -- public API --

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionBasic":
        """
        Train the model.

        X: (n, d)  feature matrix
        y: (n,)    binary labels {0, 1}
        -> self (fitted, weights_: (d,), bias_: scalar)
        """
        X = np.asarray(X, dtype=float)  # (n, d)
        y = np.asarray(y, dtype=float)  # (n,)

        if X.ndim == 1:
            X = X.reshape(-1, 1)  # (n, 1) if 1-D input
        assert X.shape[0] == y.shape[0], "X and y must have same n_samples"
        assert set(np.unique(y)).issubset({0, 1, 0.0, 1.0}), "y must be binary {0,1}"

        n_samples, n_features = X.shape  # n, d
        self._init_params(n_features)

        for i in range(self.n_iters):
            linear = X @ self.weights_ + self.bias_  # (n,d) @ (d,) + scalar -> (n,)
            y_prob = sigmoid(linear)                  # (n,)

            # gradients of BCE loss
            error = y_prob - y              # (n,)
            dw = (X.T @ error) / n_samples  # (d,n) @ (n,) -> (d,)
            db = np.mean(error) if self.fit_intercept else 0.0  # scalar

            # update
            self.weights_ -= self.lr * dw  # (d,)
            if self.fit_intercept:
                self.bias_ -= self.lr * db  # scalar

            loss = self._loss(y, y_prob)  # scalar
            self.loss_history_.append(loss)

            if self.verbose and (i % max(1, self.n_iters // 10) == 0):
                print(f"iter {i:5d} | loss {loss:.6f}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(y=1|X). X: (n, d) -> (n,) probabilities in [0,1]."""
        if self.weights_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X = np.asarray(X, dtype=float)  # (n, d)
        if X.ndim == 1:
            X = X.reshape(-1, 1)  # (n, 1)
        return sigmoid(X @ self.weights_ + self.bias_)  # (n,d) @ (d,) -> (n,)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions. X: (n, d) -> (n,) with values {0,1}."""
        return (self.predict_proba(X) >= threshold).astype(int)  # (n,)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy. X: (n, d), y: (n,) -> scalar in [0,1]."""
        y = np.asarray(y)  # (n,)
        return np.mean(self.predict(X) == y)  # scalar


def make_data():
    rng = np.random.default_rng(7)
    class_0 = rng.normal(loc=(-1.0, -1.0), scale=0.9, size=(200, 2))
    class_1 = rng.normal(loc=(1.0, 1.0), scale=0.9, size=(200, 2))
    X = np.vstack((class_0, class_1))
    y = np.concatenate((np.zeros(200, dtype=int), np.ones(200, dtype=int)))

    order = rng.permutation(len(y))
    X, y = X[order], y[order]
    split = 320
    return X[:split], y[:split], X[split:], y[split:]


if __name__ == '__main__':
    X_train, y_train, X_test, y_test = make_data()
    model = LogisticRegressionBasic(lr=0.5, n_iters=1000)
    model.fit(X_train, y_train)

    print(f'loss: {model.loss_history_[0]:.6f} -> {model.loss_history_[-1]:.6f}')
    print(f'train accuracy: {model.score(X_train, y_train):.3f}')
    print(f'test accuracy:  {model.score(X_test, y_test):.3f}')
    print('test probabilities:', np.round(model.predict_proba(X_test[:8]), 3))
    print('test predictions:  ', model.predict(X_test[:8]).tolist())
```
{: file="logistic_regression_numpy.py" }

Run the NumPy version:

```bash
python3 -m pip install numpy
python3 logistic_regression_numpy.py
```
### PyTorch implementation

```python
"""
LogisticRegressionBasicTorch.py
PyTorch implementation of LogisticRegressionBasic with matching NumPy behavior.

Features:
- Binary classification
- Batch gradient descent (manual, no autograd — mirrors NumPy code)
- Sigmoid activation
- Same API: fit / predict / predict_proba / score
- Accepts np.ndarray or torch.Tensor; returns np.ndarray for compatibility
  (internal compute is pure torch on CPU)

Shape convention: n = n_samples, d = n_features
"""

import numpy as np
import torch


def sigmoid_torch(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable sigmoid. z: (...,) -> (...,) same shape."""
    z = torch.clamp(z, -500, 500)
    return torch.sigmoid(z)  # 1 / (1 + exp(-z))


def _to_tensor(x, dtype=torch.float64) -> torch.Tensor:
    """Convert np.ndarray / list / torch.Tensor -> torch.Tensor (float64)."""
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def _to_numpy(x) -> np.ndarray:
    """torch.Tensor -> np.ndarray (or passthrough if already ndarray)."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class LogisticRegressionBasicTorch:
    """
    Basic Logistic Regression (PyTorch) trained with batch GD.

    Mirrors LogisticRegressionBasic (NumPy) exactly — same hyperparams,
    same initialization (zeros), same gradient formulas.

    Parameters
    ----------
    lr : float, learning rate
    n_iters : int, gradient steps
    fit_intercept : bool, learn bias
    verbose : bool

    Attributes
    ----------
    weights_ : torch.Tensor, shape (d,)
    bias_ : torch.Tensor, scalar (0-d)
    loss_history_ : list[float]
    """

    def __init__(
        self,
        lr: float = 0.1,
        n_iters: int = 1000,
        fit_intercept: bool = True,
        verbose: bool = False,
        dtype=torch.float64,
    ):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.dtype = dtype

        self.weights_: torch.Tensor | None = None  # (d,)
        self.bias_: torch.Tensor = torch.tensor(0.0, dtype=dtype)  # scalar
        self.loss_history_: list[float] = []

    # -- helpers --

    def _init_params(self, n_features: int) -> None:
        """Init weights (d,) and bias scalar to zeros. n_features=d."""
        self.weights_ = torch.zeros(n_features, dtype=self.dtype)  # (d,)
        self.bias_ = torch.tensor(0.0, dtype=self.dtype)           # scalar
        self.loss_history_ = []

    @staticmethod
    def _loss(y_true: torch.Tensor, y_prob: torch.Tensor) -> torch.Tensor:
        """BCE loss. y_true:(n,), y_prob:(n,) -> scalar tensor."""
        eps = 1e-15
        y_prob = torch.clamp(y_prob, eps, 1 - eps)  # (n,)
        return -torch.mean(y_true * torch.log(y_prob) + (1 - y_true) * torch.log(1 - y_prob))

    # -- API --

    def fit(self, X, y) -> "LogisticRegressionBasicTorch":
        """
        Train.

        X: (n, d)  np.ndarray or torch.Tensor
        y: (n,)    binary {0,1}
        -> self (weights_:(d,), bias_:scalar)
        """
        X_t = _to_tensor(X, dtype=self.dtype)  # (n, d)
        y_t = _to_tensor(y, dtype=self.dtype)  # (n,)
        if X_t.ndim == 1:
            X_t = X_t.reshape(-1, 1)  # (n,1)

        assert X_t.shape[0] == y_t.shape[0], "X and y must have same n"
        # binary check (allow 0/1 floats)
        assert set(torch.unique(y_t).tolist()).issubset({0, 1, 0.0, 1.0}), "y must be binary {0,1}"

        n_samples, n_features = X_t.shape  # n, d
        self._init_params(n_features)

        for i in range(self.n_iters):
            linear = X_t @ self.weights_ + self.bias_  # (n,d)@(d,)->(n,)
            y_prob = sigmoid_torch(linear)              # (n,)

            error = y_prob - y_t              # (n,)
            dw = (X_t.T @ error) / n_samples  # (d,n)@(n,)->(d,)
            db = torch.mean(error) if self.fit_intercept else torch.tensor(0.0, dtype=self.dtype)  # scalar

            # manual GD step (no autograd)
            self.weights_ = self.weights_ - self.lr * dw  # (d,)
            if self.fit_intercept:
                self.bias_ = self.bias_ - self.lr * db  # scalar

            loss = self._loss(y_t, y_prob)  # scalar
            self.loss_history_.append(loss.item())

            if self.verbose and (i % max(1, self.n_iters // 10) == 0):
                print(f"iter {i:5d} | loss {loss.item():.6f}")

        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return P(y=1|X). X:(n,d) -> (n,) np.ndarray in [0,1]."""
        if self.weights_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_t = _to_tensor(X, dtype=self.dtype)  # (n,d)
        if X_t.ndim == 1:
            X_t = X_t.reshape(-1, 1)
        proba = sigmoid_torch(X_t @ self.weights_ + self.bias_)  # (n,)
        return _to_numpy(proba)  # (n,)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """Binary predictions. X:(n,d) -> (n,) {0,1} np.ndarray."""
        return (self.predict_proba(X) >= threshold).astype(int)  # (n,)

    def score(self, X, y) -> float:
        """Accuracy. X:(n,d), y:(n,) -> scalar in [0,1]."""
        y_np = np.asarray(y)  # (n,)
        return float(np.mean(self.predict(X) == y_np))  # scalar


def make_data():
    rng = np.random.default_rng(7)
    class_0 = rng.normal(loc=(-1.0, -1.0), scale=0.9, size=(200, 2))
    class_1 = rng.normal(loc=(1.0, 1.0), scale=0.9, size=(200, 2))
    X = np.vstack((class_0, class_1))
    y = np.concatenate((np.zeros(200, dtype=int), np.ones(200, dtype=int)))

    order = rng.permutation(len(y))
    X, y = X[order], y[order]
    split = 320
    return X[:split], y[:split], X[split:], y[split:]


if __name__ == '__main__':
    X_train, y_train, X_test, y_test = make_data()
    model = LogisticRegressionBasicTorch(lr=0.5, n_iters=1000)
    model.fit(X_train, y_train)

    print(f'loss: {model.loss_history_[0]:.6f} -> {model.loss_history_[-1]:.6f}')
    print(f'train accuracy: {model.score(X_train, y_train):.3f}')
    print(f'test accuracy:  {model.score(X_test, y_test):.3f}')
    print('test probabilities:', np.round(model.predict_proba(X_test[:8]), 3))
    print('test predictions:  ', model.predict(X_test[:8]).tolist())
```
{: file="logistic_regression_torch.py" }

Run the PyTorch version:

```bash
python3 -m pip install numpy torch
python3 logistic_regression_torch.py
```

Both scripts should show the loss falling from about **0.693** to **0.119**, with training accuracy around **0.947** and held-out accuracy around **0.963**. The first eight probabilities and predictions also match because both implementations use the same data, zero initialization, and gradient updates.

## What this implementation teaches

The sigmoid is the probability model. The loss comes from maximum likelihood. The gradient update estimates the weights that connect the input features to log odds. These are separate steps in the derivation, and the code makes each one visible.

The example implements binary classification with batch gradient descent. Chapter 6 also presents quasi-Newton learning and extends logistic regression to multiple classes. Those methods build on the same model definition, while using different optimization or output structures.
