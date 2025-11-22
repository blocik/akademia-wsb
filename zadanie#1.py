import urllib.request
import numpy as np
import cv2
import matplotlib.pyplot as plt

url = "https://images.unsplash.com/photo-1504215680853-026ed2a45def?w=900"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
resp = urllib.request.urlopen(req)
img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.title("Oryginalny obraz")
plt.axis("off")
plt.show()

h, w = img.shape[:2]
img_resized = cv2.resize(img, (w // 2, h // 2))

img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

img_rot = cv2.rotate(img_gray, cv2.ROTATE_90_CLOCKWISE)

plt.imshow(img_rot, cmap="gray")
plt.title("Wynikowy obraz")
plt.axis("off")
plt.show()

print("Macierz obrazu (tablica liczb):")
print(img_rot)
