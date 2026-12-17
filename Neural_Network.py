import numpy as np
import pandas as pd
import matplotlib as plt
def sigmoid(z):
    g_z=1/(1+np.exp(-z))
    return g_z
def relu(z):
    return np.maximum(0, z)
def my_dense(a_in, W, b, activation):
    units = W.shape[1]
    a_out = np.zeros(units)
    for j in range(units):
        w = W[:, j]
        z = np.dot(w, a_in) + b[j]
        if activation == "sigmoid":
            a_out[j] = sigmoid(z)
        elif activation == "relu":
            a_out[j] = relu(z)
    return a_out
def user_selection(x):
    hidden_layer_no=int(input("Enter the number of hidden layers: "))
    a_prev=x
    units = []
    activations=[]
    weights = []
    biases = []
    for i in range(hidden_layer_no):
        n = int(input(f"Enter the number of neurons in layer {i+1}: "))
        activation_choice=int(input(f"Choose the activation function for layer number {i+1}:\n1- sigmoid\n2- relu\n"))
        units.append(n)
        if (activation_choice==1):
            activations.append("sigmoid")
        elif(activation_choice==2):
            activations.append("relu")
        else:
            print("wrong selection")
            return
    for i in range(hidden_layer_no):
        n_prev = len(a_prev)
        n_current = units[i]
        W = np.random.randn(n_prev, n_current)
        b = np.random.randn(n_current)
        weights.append(W)
        biases.append(b)
        a_prev = my_dense(a_prev, W, b, activations[i])
    W_out = np.random.randn(len(a_prev), 1)
    b_out = np.random.randn(1)
    weights.append(W_out)
    biases.append(b_out)
    output = my_dense(a_prev, W_out, b_out, "sigmoid")
    return weights, biases, output