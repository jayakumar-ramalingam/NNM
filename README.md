# Basic NNM POC

A tiny, dependency-free neural network model proof of concept.

The POC trains a two-layer multilayer perceptron on XOR using plain Python. It is intentionally small so the mechanics are easy to inspect:

- forward pass with sigmoid activations
- binary cross-entropy loss
- backpropagation
- deterministic initialization for repeatable runs

## Run

```sh
python3 nnm_poc.py
```

Expected output includes training progress and final predictions close to:

```text
0 xor 0 -> 0
0 xor 1 -> 1
1 xor 0 -> 1
1 xor 1 -> 0
```

## Test

```sh
python3 -m unittest
```

