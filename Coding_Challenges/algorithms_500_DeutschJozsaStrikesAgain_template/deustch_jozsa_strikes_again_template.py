#! /usr/bin/python3

import sys
from pennylane import numpy as np
import pennylane as qml


def deutsch_jozsa(fs):
    """Function that determines whether four given functions are all of the same type or not.

    Args:
        - fs (list(function)): A list of 4 quantum functions. Each of them will accept a 'wires' parameter.
        The first two wires refer to the input and the third to the output of the function.

    Returns:
        - (str) : "4 same" or "2 and 2"
    """

    # QHACK #
    dev = qml.device("default.qubit", wires=3, shots=1)
    
    measurements = []
    
    for i in range(len(fs)):
        
        @qml.qnode(dev)
        def circuit():
            # if i == 1:
            #     qml.PauliX(wires=0)
            # elif i == 2:
            #     qml.PauliX(wires=1)
            # elif i == 3:
            #     qml.PauliX(wires=0)
            #     qml.PauliX(wires=1)
            qml.Hadamard(wires=0)
            qml.Hadamard(wires=1)
            qml.PauliX(wires=2)
            qml.Hadamard(wires=2)
            fs[i](wires=[0,1,2])
            qml.Hadamard(wires=0)
            qml.Hadamard(wires=1)
            return qml.sample(qml.PauliZ(0)), qml.sample(qml.PauliZ(1))
        # print(qml.draw(circuit)())
        result = circuit()
        # print(result)
        if result[0] == 1 and result[1] == 1:
            measurements.append(0)
        else:
            measurements.append(1)
    # print("measurements:", measurements)
    if sum(measurements) == 0 or sum(measurements) == 4:
        answer = "4 same"
    else:
        answer = "2 and 2"
    return answer    
    # QHACK #


if __name__ == "__main__":
    # DO NOT MODIFY anything in this code block
    inputs = sys.stdin.read().split(",")
    numbers = [int(i) for i in inputs]

    # Definition of the four oracles we will work with.

    def f1(wires):
        qml.CNOT(wires=[wires[numbers[0]], wires[2]])
        qml.CNOT(wires=[wires[numbers[1]], wires[2]])

    def f2(wires):
        qml.CNOT(wires=[wires[numbers[2]], wires[2]])
        qml.CNOT(wires=[wires[numbers[3]], wires[2]])

    def f3(wires):
        qml.CNOT(wires=[wires[numbers[4]], wires[2]])
        qml.CNOT(wires=[wires[numbers[5]], wires[2]])
        qml.PauliX(wires=wires[2])

    def f4(wires):
        qml.CNOT(wires=[wires[numbers[6]], wires[2]])
        qml.CNOT(wires=[wires[numbers[7]], wires[2]])
        qml.PauliX(wires=wires[2])

    output = deutsch_jozsa([f1, f2, f3, f4])
    print(f"{output}")
