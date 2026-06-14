
from class1 import class1
from class2 import class2
from class3 import class3


import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import os


class class1:
    def __init__(self, folder_paths, labels, size=(32, 32)):
        self.folder_paths = folder_paths
        self.labels = labels
        self.size = size

    def load_images_from_folder(self, folder, label):
        images = []
        for filename in os.listdir(folder):
            img_path = os.path.join(folder, filename)
            if filename.lower().endswith(('.jpg',  '.png')):
                try:
                    img = Image.open(img_path).convert('RGB')
                    img = img.resize(self.size)
                    img_array = np.array(img).flatten()
                    images.append(img_array)
                except Exception as e:
                    print(f" faildddd {img_path}: {e}")
        labels = [label] * len(images)
        return images, labels

    def load_data(self):
        X, y = [], []
        for folder, label in zip(self.folder_paths, self.labels):
            images, labels = self.load_images_from_folder(folder, label)
            X.extend(images)
            y.extend(labels)
        X = np.array(X, dtype=np.float32)
        y = np.array(y)

        return X, y


def check_folders(folders):
    for folder in folders:
        if os.path.exists(folder):
            print(f" we found it!  {folder} ")
            print(f" folder include : {os.listdir(folder)}")
        else:
            print(f" not found !  {folder}")


folder_paths = [
    '/Users/apple/Desktop/ai_proj/images/butterfly',
    '/Users/apple/Desktop/ai_proj/images/cat',
    '/Users/apple/Desktop/ai_proj/images/turtle'
]

labels = [0, 1, 2]  # 0 للفراشة، 1 للقط، 2 للسلحفاة


data_loader = class1(folder_paths, labels)
X, y = data_loader.load_data()

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


models = class2(X_train, y_train, X_test, y_test)
nb_predictions, nb_model = models.train_naive_bayes()
dt_predictions, dt_model = models.train_decision_tree()
mlp_predictions, mlp_model = models.train_mlp()


evaluator = class3(y_test)
evaluator.evaluate(nb_predictions, "Naive Bayes")
evaluator.evaluate(dt_predictions, "Decision Tree")
evaluator.evaluate(mlp_predictions, "MLP")


evaluator.plot_confusion_matrix(confusion_matrix(y_test, nb_predictions), 'Naive Bayes Confusion Matrix')
evaluator.plot_confusion_matrix(confusion_matrix(y_test, dt_predictions), 'Decision Tree Confusion Matrix')
evaluator.plot_confusion_matrix(confusion_matrix(y_test, mlp_predictions), 'MLP Confusion Matrix')
