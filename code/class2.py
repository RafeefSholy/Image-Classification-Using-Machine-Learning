from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

class class2:
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

    def train_naive_bayes(self):
        nb_model = GaussianNB()
        nb_model.fit(self.X_train, self.y_train)  # Naive B
        predictions = nb_model.predict(self.X_test)
        return predictions, nb_model

    def train_decision_tree(self):
        dt_model = DecisionTreeClassifier()
        dt_model.fit(self.X_train, self.y_train)  #Decision Tree
        predictions = dt_model.predict(self.X_test)
        return predictions, dt_model

    def train_mlp(self):
        mlp_model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500)
        mlp_model.fit(self.X_train, self.y_train)  # mlp
        predictions = mlp_model.predict(self.X_test)
        return predictions, mlp_model
