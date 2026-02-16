from flask import Flask,render_template,request
from PIL import Image
import io 
from ultralytics import YOLO
import base64
import cv2

model = YOLO("yolo11n.pt")

app = Flask(__name__)

@app.route("/test_flask")
def main():
    return render_template('hello.html')

@app.route("/predict", methods=["POST"])
def predict():
    file_upload = request.files["image_upload"]
    if file_upload:
        image = Image.open(io.BytesIO(file_upload.read())).convert("RGB")
        rs = model.predict(image, conf=0.8)

        # ส่งรูปที่ Bounding Box กลับไปให้ User
        im = rs[0].plot()
        rs_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        rs_img = Image.fromarray(rs_rgb)
        buffered = io.BytesIO()
        rs_img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")


        # Send text to user
        detections =[]


        if rs[0].boxes is None or len(rs[0].boxes)== 0:
            detections.append({
                "class" : "Not found",
                "conf" : None
            })
        else:
            for cls_id,conf in zip(rs[0].boxes.cls,rs[0].boxes.conf):
                detections.append({
                    "class" : rs[0].names[int(cls_id)],
                    "conf" : float(conf)
                })

        return render_template("result.html",text_detections=detections,imageDetect=img_str)

if __name__ == '__main__':
    app.run(host="0.0.0.0",port=2569,debug=True)