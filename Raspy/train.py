# train.py
import cv2, os, numpy as np

data_path = "dataset"
faces = []
labels = []
label_map = {}
label_id = 0

for person in os.listdir(data_path):
    label_map[label_id] = person
    person_path = os.path.join(data_path, person)

    for img in os.listdir(person_path):
        img_path = os.path.join(person_path, img)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        faces.append(gray)
        labels.append(label_id)

    label_id += 1

recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
recognizer.train(faces, np.array(labels))
recognizer.save("model.yml")

np.save("labels.npy", label_map)
print("Training complete")