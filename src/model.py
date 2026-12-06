import numpy as np


class LinearRegressionScratch:

    def __init__(self, learning_rate=0.01, epochs=1000):

        # Controls how much weights change during each update
        self.learning_rate = learning_rate

        # Number of training iterations
        self.epochs = epochs

        # Model parameters
        self.weights = None
        self.bias = None

        # Stores loss after every epoch
        self.loss_history = []


    def fit(self, X, y):

        # Get number of rows and columns
        n_samples, n_features = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0

        y = np.asarray(y)

        # Gradient descent training loop
        for epoch in range(self.epochs):

            # Forward propagation
            y_predicted = np.dot(X, self.weights) + self.bias

            # Calculate prediction error
            error = y_predicted - y

            # Calculate Mean Squared Error
            loss = np.mean(error ** 2)

            self.loss_history.append(loss)

            # Calculate gradients
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db


    def predict(self, X):

        # Generate predictions using learned parameters
        return np.dot(X, self.weights) + self.bias
