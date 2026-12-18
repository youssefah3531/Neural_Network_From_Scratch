
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split


######################### Adham Part ###########################

mnist = tf.keras.datasets.mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Select only digits 0 and 1
train_mask = (y_train == 0) | (y_train == 1)
X_train = X_train[train_mask]
y_train = y_train[train_mask]

test_mask = (y_test == 0) | (y_test == 1)
X_test = X_test[test_mask]
y_test = y_test[test_mask]

# Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0

# Flattening
X_train = X_train.reshape(X_train.shape[0], 784)
X_test = X_test.reshape(X_test.shape[0], 784)

# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)



######################### Youssef Part ###########################

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def my_dense(a_in, W, b, activation):

    z = np.dot(a_in, W) + b

    if activation == "sigmoid":
        a_out = sigmoid(z)

    elif activation == "relu":
        a_out = relu(z)

    return a_out, z


def user_selection(input_size=784):

    hidden_layer_no = int(input("Enter the number of hidden layers: "))

    units = []
    activations = []

    # User chooses network architecture
    for i in range(hidden_layer_no):

        n = int(input(f"Enter number of neurons in layer {i+1}: "))

        activation_choice = int(input(
            f"Choose activation for layer {i+1}:\n"
            "1- sigmoid\n"
            "2- relu\n"
        ))

        if activation_choice == 1:
            activation = "sigmoid"

        elif activation_choice == 2:
            activation = "relu"

        else:
            print("Wrong selection")
            return None

        units.append(n)
        activations.append(activation)

    weights = []
    biases = []

    n_prev = input_size

    # Initialize hidden layers
    for i in range(hidden_layer_no):

        n_current = units[i]

        if activations[i] == "relu":
            # He Initialization
            W = np.random.randn(n_prev, n_current) * np.sqrt(2 / n_prev)

        elif activations[i] == "sigmoid":
            # Xavier Initialization
            W = np.random.randn(n_prev, n_current) * np.sqrt(1 / n_prev)

        b = np.zeros(n_current)

        weights.append(W)
        biases.append(b)

        n_prev = n_current

    # Output layer (Sigmoid + Xavier Initialization)
    W_out = np.random.randn(n_prev, 1) * np.sqrt(1 / n_prev)
    b_out = np.zeros(1)

    weights.append(W_out)
    biases.append(b_out)

    return weights, biases, activations


def forward_propagation(X, weights, biases, activations):

    A = X

    all_A = [X]
    all_Z = []

    # Hidden layers
    for i in range(len(weights) - 1):

        A, Z = my_dense(
            A,
            weights[i],
            biases[i],
            activations[i]
        )

        all_A.append(A)
        all_Z.append(Z)

    # Output layer uses Sigmoid
    output, Z_out = my_dense(
        A,
        weights[-1],
        biases[-1],
        "sigmoid"
    )

    all_A.append(output)
    all_Z.append(Z_out)

    return output, all_A, all_Z


######################### Arwa Part ###########################

def binary_cross_entropy(y_true, y_pred):

    y_true = np.asarray(y_true).reshape(-1, 1)

    epsilon = 1e-7

    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


######################### Menna Part ###########################

def sigmoid_derivative(z):

    s = sigmoid(z)

    return s * (1 - s)


def relu_derivative(z):

    return (z > 0).astype(float)


def backpropagation(y, weights, all_A, all_Z, activations):

    y = np.asarray(y).reshape(-1, 1)

    m = y.shape[0]

    L = len(weights)

    dW = [None] * L
    db = [None] * L

    # Output layer gradient
    dZ = all_A[-1] - y

    # Move backward through all layers
    for l in range(L - 1, -1, -1):

        # Calculate gradients
        dW[l] = np.dot(all_A[l].T, dZ) / m

        db[l] = np.sum(dZ, axis=0) / m

        # Calculate gradient for previous layer
        if l > 0:

            dA_prev = np.dot(dZ, weights[l].T)

            activation = activations[l - 1]

            if activation == "sigmoid":

                dZ = dA_prev * sigmoid_derivative(all_Z[l - 1])

            elif activation == "relu":

                dZ = dA_prev * relu_derivative(all_Z[l - 1])

    return dW, db


def gradient_descent(weights, biases, dW, db, learning_rate):

    for l in range(len(weights)):

        weights[l] = weights[l] - learning_rate * dW[l]

        biases[l] = biases[l] - learning_rate * db[l]

    return weights, biases


######################### Arwa Part ###########################

def train_model(X_train, y_train, X_val, y_val,
                weights, biases, activations,
                epochs=50, learning_rate=0.1, batch_size=32):

    m = X_train.shape[0]

    for epoch in range(epochs):
        indices = np.random.permutation(m)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            output, all_A, all_Z = forward_propagation(
                X_batch, weights, biases, activations
            )

            dW, db = backpropagation(
                y_batch, weights, all_A, all_Z, activations
            )

            weights, biases = gradient_descent(
                weights, biases, dW, db, learning_rate
            )

        train_output, _, _ = forward_propagation(
            X_train, weights, biases, activations
        )

        train_loss = binary_cross_entropy(y_train, train_output)
        val_output, _, _ = forward_propagation(
            X_val, weights, biases, activations
        )

        val_loss = binary_cross_entropy(y_val, val_output)
        val_predictions = (val_output >= 0.5).astype(int)
        val_accuracy = np.mean(
            val_predictions.reshape(-1) == y_val.reshape(-1)
        ) * 100

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

    return weights, biases

######################### Arwa Part ###########################
def predict(sample, weights, biases, activations):

    sample = np.asarray(sample, dtype=float)
    sample = sample.reshape(1, 784)
    output, _, _ = forward_propagation(
        sample, weights, biases, activations
    )
    predicted_class = 1 if output[0, 0] >= 0.5 else 0
    print("Predicted Class:", predicted_class)
    return predicted_class

######################### Arwa Part ###########################
def evaluate_model(X_test, y_test,
                   weights, biases, activations):
    output, _, _ = forward_propagation(
        X_test, weights, biases, activations
    )
    test_loss = binary_cross_entropy(y_test, output)
    predictions = (output >= 0.5).astype(int)
    accuracy = np.mean(
        predictions.reshape(-1) == y_test.reshape(-1)
    ) * 100
    print("\n===== Model Evaluation =====")
    print("Test Loss:", round(test_loss, 4))
    print("Test Accuracy:", round(accuracy, 2), "%")
    return accuracy
######################### Arwa Part ###########################  
######################## Main  ######################
result = user_selection()
if result is not None:
    weights, biases, activations = result
    epochs = int(input("Enter number of epochs: "))
    learning_rate = float(input("Enter learning rate: "))
    batch_size = int(input("Enter batch size: "))
    # Train the neural network
    weights, biases = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        weights,
        biases,
        activations,
        epochs,
        learning_rate,
        batch_size
    )
    evaluate_model(
        X_test,
        y_test,
        weights,
        biases,
        activations
    )
    print("\n===== Prediction Example =====")
    predict(
        X_test[0],
        weights,
        biases,
        activations
    )
