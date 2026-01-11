from flask import Flask, request, render_template, send_file
from pyngrok import ngrok
from PIL import Image, ImageDraw, ImageFont
import torch
import io

app = Flask(__name__)


@app.route("/")
def hello_world():
    return render_template('index.html')

# Connect to ngrok with the new authtoken
public_url = ngrok.connect(5000).public_url
print(f" * Tunnel URL: {public_url}")

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='/content/drive/MyDrive/best.pt')

@app.route("/", methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return 'No file part'
        file = request.files['file']
        if file.filename == '':
            return 'No selected file'
        if file:
            # Load image
            img = Image.open(file.stream)

            # Perform inference
            results = model(img)
            detected_objects = results.xyxy[0] if isinstance(results.xyxy, list) else results.xyxy

            # Draw results on the image
            draw = ImageDraw.Draw(img)
            font = ImageFont.load_default()
            for det in detected_objects:
                xyxy = det[:4].cpu().numpy().astype(int)
                label = f'{model.names[int(det[5])]} {det[4]:.2f}'
                draw.rectangle(xyxy.tolist(), outline='orange', width=5)  # Adjusted width for better visualization
                # draw.text((xyxy[0], xyxy[1]), label, fill='blue', font=font)
                draw.text((xyxy[0], xyxy[1]), label, fill='white', font=ImageFont.truetype("/content/drive/MyDrive/arial.ttf", size=50))


            # Save the modified image to a BytesIO object
            img_io = io.BytesIO()
            img.save(img_io, 'JPEG')
            img_io.seek(0)

            return send_file(img_io, mimetype='image/jpeg')

    # return render_template('index.html')

if __name__ == '__main__':
    app.run(port=5000)
