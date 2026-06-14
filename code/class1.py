import os
import numpy as np
from PIL import Image


class class1:
    def __init__(self, folder_paths, labels, size=(32, 32)):
        self.folder_paths = folder_paths
        self.labels = labels
        self.size = size

    def load_images_from_folder(self, folder, label):
        images = []
        for filename in os.listdir(folder):
            img_path = os.path.join(folder, filename)
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):

                img = Image.open(img_path)
                img = img.resize(self.size)
                img = np.array(img).flatten()
                images.append(img)
        labels = [label] * len(images)
        return images, labels

    def load_data(self):
        X, y = [], []
        for folder, label in zip(self.folder_paths, self.labels):
            images, labels = self.load_images_from_folder(folder, label)
            X.extend(images)
            y.extend(labels)
        return np.array(X), np.array(y)
