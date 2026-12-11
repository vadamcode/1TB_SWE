import json
import sys
import time

import numpy as np
from tensorflow import keras
from keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions, preprocess_input


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "sample/dog.jpg"
    dst = sys.argv[2] if len(sys.argv) > 2 else "sample/output.json"

    model = MobileNetV2(weights="imagenet")  # weights are downloaded once and cached

    img = keras.utils.load_img(src, target_size=(224, 224))
    x = preprocess_input(np.expand_dims(keras.utils.img_to_array(img), 0))

    start = time.time()
    preds = model.predict(x, verbose=0)
    elapsed = time.time() - start

    top5 = [{"class": name, "probability": round(float(p), 4)} for _, name, p in decode_predictions(preds, top=5)[0]]
    for r in top5:
        print(f"{r['probability']:.3f}  {r['class']}")
    print(f"Inference time: {elapsed * 1000:.0f} ms")

    with open(dst, "w", encoding="utf-8") as f:
        json.dump({"model": "MobileNetV2 (ImageNet)", "image": src, "ms": round(elapsed * 1000), "top5": top5}, f, indent=2)
    print(f"Saved -> {dst}")


if __name__ == "__main__":
    main()
