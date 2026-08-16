import sys
import pennylane as qml
from pennylane import numpy as np
import pennylane.optimize as optimize
from functools import partial

DATA_SIZE = 250


def square_loss(labels, predictions):
    """Computes the standard square loss between model predictions and true labels.

    Args:
        - labels (list(int)): True labels (1/-1 for the ordered/disordered phases)
        - predictions (list(int)): Model predictions (1/-1 for the ordered/disordered phases)

    Returns:
        - loss (float): the square loss
    """

    loss = 0
    for l, p in zip(labels, predictions):
        loss = loss + (l - p) ** 2

    loss = loss / len(labels)
    return loss


def accuracy(labels, predictions):
    """Computes the accuracy of the model's predictions against the true labels.

    Args:
        - labels (list(int)): True labels (1/-1 for the ordered/disordered phases)
        - predictions (list(int)): Model predictions (1/-1 for the ordered/disordered phases)

    Returns:
        - acc (float): The accuracy.
    """

    acc = 0
    for l, p in zip(labels, predictions):
        if abs(l - p) < 1e-5:
            acc = acc + 1
    acc = acc / len(labels)

    return acc


def classify_ising_data(ising_configs, labels):
    """Learn the phases of the classical Ising model.

    Args:
        - ising_configs (np.ndarray): 250 rows of binary (0 and 1) Ising model configurations
        - labels (np.ndarray): 250 rows of labels (1 or -1)

    Returns:
        - predictions (list(int)): Your final model predictions

    Feel free to add any other functions than `cost` and `circuit` within the "# QHACK #" markers 
    that you might need.
    """

    # QHACK #

    num_wires = ising_configs.shape[1] 
    dev = qml.device("default.qubit", wires=num_wires) 
    
    eps = 0.6
    
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    # Define a variational circuit below with your needed arguments and return something meaningful
    @qml.qnode(dev, diff_method="finite-diff")
    def circuit(config, thetas):
        n_qub = len(config)
        for x in range(n_qub):
            if config[x] == 1:
                qml.PauliX(wires=x)
            qml.RY(thetas[x], wires=x)
        for x in range(n_qub):
            for y in range(x):
                if x != y:
                    qml.CZ(wires=[y,x])
        for x in range(n_qub):
            qml.RY(thetas[x+n_qub], wires=x)
        for x in range(n_qub):
            for y in range(x):
                if x != y:
                    qml.CZ(wires=[y,x])
        for x in range(n_qub):
            qml.RY(thetas[x+2*n_qub], wires=x)
            
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qub)]
    
    def predict(config, thetas):
        thetas_arr = thetas
        results = circuit(config,thetas_arr)
        # print('results:', results, '\nwith theta:', thetas)
        mag = sum(results)/4
        # print(mag/abs(mag))
        if mag > -eps and mag < eps:
            return -1
        else:
            return 1
        # return -np.cos(np.pi*mag)
    
    # Define a cost function below with your needed arguments
    def cost(thetas, X, Y):

        # QHACK #
        
        # Insert an expression for your model predictions here
        predictions = [predict(config, thetas) for config in X]
        
        # QHACK #

        return square_loss(Y, predictions) # DO NOT MODIFY this line

    # optimize your circuit here
    eps_start = 0.001
    theta = np.array([np.random.random()*eps_start for i in range(3*num_wires)], requires_grad=True)
    # print('theta_init:', theta)
    opt = qml.GradientDescentOptimizer(stepsize=.3)
    max_iterations = 80
    batch_size = 30
    conv_tol = 1e-06

    for _ in range(max_iterations):
        batch_index = np.random.randint(0, len(ising_configs), (batch_size,))
        X_batch = ising_configs[batch_index]
        Y_batch = labels[batch_index]
        # print("cost:",cost(theta,X_batch,Y_batch))
        theta, _, _ = opt.step(cost, theta, X_batch, Y_batch)
        pred_batch = []
        for config in X_batch:
            predicted = predict(config, theta)
            if predicted < 0:
                pred_batch.append(-1)
            else:
                pred_batch.append(1)
        # print("        acc:",accuracy(Y_batch, pred_batch))
        # print("theta:", theta)
    predictions = []
    for config in ising_configs:
        predicted = predict(config, theta)
        if predicted < 0:
            predictions.append(-1)
        else:
            predictions.append(1)
    # print("prediction accuracy:",accuracy(labels,predictions))
    # # QHACK #

    return predictions


if __name__ == "__main__":
    inputs = np.array(
        sys.stdin.read().split(","), dtype=int, requires_grad=False
    ).reshape(DATA_SIZE, -1)
    ising_configs = inputs[:, :-1]
    labels = inputs[:, -1]
    predictions = classify_ising_data(ising_configs, labels)
    print(*predictions, sep=",")
