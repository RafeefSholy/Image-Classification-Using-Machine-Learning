from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

import numpy as np

class class3:
    def __init__(self, y_test):
        self.y_test = y_test

    def evaluate(self, predictions, model_name):
        print(f"{model_name} Accuracy:", accuracy_score(self.y_test, predictions))
        print(f"{model_name} Confusion Matrix:\n", confusion_matrix(self.y_test, predictions))
        print(f"{model_name} Classification Report:\n", classification_report(self.y_test, predictions))

    def plot_confusion_matrix(self, cm, title):
        plt.figure(figsize=(6, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(np.unique(self.y_test)))
        plt.xticks(tick_marks, np.unique(self.y_test))
        plt.yticks(tick_marks, np.unique(self.y_test))
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.tight_layout()
        plt.show()
