import gradio as gr
from ultralytics import YOLO
from PIL import Image

model = YOLO("best.pt")

def detect_subway_objects(image, confidence, image_size):
    if image is None:
        return None, "Please upload an image first."

    results = model.predict(source=image, conf=confidence, imgsz=image_size)
    annotated_image = Image.fromarray(results[0].plot())

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        summary = "No objects detected. Try lowering the confidence threshold."
    else:
        class_names = results[0].names
        detected = {}

        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = class_names[cls_id]
            detected[cls_name] = detected.get(cls_name, 0) + 1

        summary = "Detection Summary:\n\n"
        for cls_name, count in detected.items():
            summary += f"• {cls_name}: {count}\n"

    return annotated_image, summary


custom_css = """
.gradio-container {
    background: #f7f9fc !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

#header {
    background: linear-gradient(135deg, #0f172a, #1e3a8a);
    color: white;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);
}

#header h1 {
    color: #ffffff !important;
    margin: 0;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: 0.3px;
}

#header p {
    color: #dbeafe !important;
    margin-top: 12px;
    font-size: 17px;
}

.panel {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
}

.section-title {
    font-size: 20px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 12px;
}

#footer {
    text-align: center;
    margin-top: 24px;
    padding: 16px;
    color: #475569;
    font-size: 14px;
}

button.primary {
    background: #2563eb !important;
    color: white !important;
    border: none !important;
    font-weight: 700 !important;
}

button.primary:hover {
    background: #1d4ed8 !important;
}
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:

    gr.HTML(
        """
        <div id="header">
            <h1>NYC Subway Sign Detection</h1>
            <p>YOLOv8-based detection of display boards and train symbols</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(elem_classes="panel"):
            gr.HTML('<div class="section-title">Upload Image</div>')

            input_image = gr.Image(
                type="pil",
                label="Subway Image"
            )

            confidence = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=0.25,
                step=0.05,
                label="Confidence Threshold"
            )

            image_size = gr.Slider(
                minimum=320,
                maximum=960,
                value=640,
                step=32,
                label="Image Size"
            )

            with gr.Row():
                detect_btn = gr.Button("Run Detection", variant="primary")
                clear_btn = gr.ClearButton(value="Clear")

        with gr.Column(elem_classes="panel"):
            gr.HTML('<div class="section-title">Detection Result</div>')

            output_image = gr.Image(
                type="pil",
                label="Annotated Output"
            )

            output_text = gr.Textbox(
                label="Detection Summary",
                lines=7
            )

    gr.HTML(
        """
        <div id="footer">
            Developed by <b>Manis Chaudhary</b> | Deep Learning Deployment
        </div>
        """
    )

    detect_btn.click(
        fn=detect_subway_objects,
        inputs=[input_image, confidence, image_size],
        outputs=[output_image, output_text]
    )

    clear_btn.add([input_image, output_image, output_text])

if __name__ == "__main__":
    demo.launch()