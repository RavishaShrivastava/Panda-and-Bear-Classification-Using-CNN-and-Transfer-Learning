from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from PIL import Image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = tf.keras.models.load_model("model.h5")

def preprocess_image(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_path = None

    if request.method == "POST":
        file = request.files["file"]

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            img_array = preprocess_image(filepath)
            pred = model.predict(img_array)
            pred_value = pred[0][0]
            confidence = pred_value if pred_value > 0.5 else 1 - pred_value
            threshold_low = 0.3
            threshold_high = 0.7
            print(confidence)
            if float(confidence *100) >= float(98):
                if pred_value > threshold_high:
                    prediction = "It's a Panda"
                elif pred_value < threshold_low:
                    prediction = "It's a Bear"
            else:
                prediction = f"Unknown Image"

            image_path = filepath

    return render_template("index.html", prediction=prediction, image_path=image_path)

if __name__ == "__main__":
    app.run(debug=True)