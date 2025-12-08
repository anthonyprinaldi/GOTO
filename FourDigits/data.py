import numpy as np

training_examples = np.stack(
    [
        np.array([1,1,1,0]),
        np.array([1,1,0,0]),
        np.array([1,0,1,0]),
        np.array([1,0,0,0]),
        np.array([0,1,1,0]),
        np.array([0,1,0,0]),
        np.array([0,0,1,0]),
        np.array([0,0,0,0]),
    ],
    axis=0
)

training_examples_scaled = training_examples.copy() * 0.67 + 0.5

testing_examples = np.array([1, 1, 1, 1]).reshape(1, -1)