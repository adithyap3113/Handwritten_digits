import numpy as np
import cv2
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

model = load_model("mnist_cnn.h5")
img = cv2.imread('5_digit.png', cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Could not load image '5_digit.png'")
    exit()


img = cv2.resize(img, (28, 28))


img = img.reshape(1, 28, 28, 1).astype('float32') / 255.0


pred = model.predict(img)
digit = np.argmax(pred)
print('Predicted Digit:', digit)

plt.imshow(img.reshape(28, 28), cmap='gray')
plt.title(f'Predicted Digit: {digit}')
plt.show()
