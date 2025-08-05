from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import os, json, gc
from fpdf import FPDF
from datetime import datetime
from collections import Counter
import streamlit as st

st.set_page_config(layout="wide")

# ----------------------------- SETUP -----------------------------

@st.cache_resource
def load_model():
    return YOLO("best.pt")  # Replace with your model path

model = load_model()

HISTORY_FILE = "disease_history.json"

# ----------------------------- FUNCTIONS -----------------------------

def detect(image):
    image_resized = image.resize((640, 640))
    results = model.predict(image_resized, verbose=False)[0]

    labels = [results.names[int(cls)] for cls in results.boxes.cls]
    confidences = [float(conf) for conf in results.boxes.conf]

    if not labels:
        return ["No disease detected"], [], results

    return labels, confidences, results


def draw_boxes(image, results):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        x1, y1, x2, y2 = map(int, box.tolist())
        label = results.names[int(cls)]
        conf_text = f"{conf:.2f}"
        text = f"{label} {conf_text}"

        # Use textbbox instead of deprecated textsize
        text_bbox = draw.textbbox((x1, y1), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.rectangle([x1, y1 - text_height, x1 + text_width, y1], fill="red")
        draw.text((x1, y1 - text_height), text, fill="white", font=font)

    return image


def log_prediction(predictions):
    entry = {"timestamp": str(datetime.now()), "results": predictions}
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r') as f:
                history = json.load(f)
        except:
            history = []
    history.append(entry)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

def generate_pdf(predictions, confidences):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Plant Disease Detection Report", ln=True, align='C')
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(5)
    pdf.cell(200, 10, txt="Prediction(s) and Confidence Scores:", ln=True)
    pdf.ln(5)
    for pred, conf in zip(predictions, confidences):
        pdf.cell(200, 10, txt=f"- {pred}: {conf:.2%}", ln=True)
    report_path = "report.pdf"
    pdf.output(report_path)
    return report_path


# ----------------------------- STREAMLIT UI -----------------------------

st.title("🌿 FARM-DOCTOR ")

uploaded_file = st.file_uploader("📤 Upload a plant leaf image", type=["jpg", "jpeg", "png"])
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    # Display preview
    max_width = 300
    ratio = max_width / image.width
    new_height = int(image.height * ratio)
    st.image(image.resize((max_width, new_height)), caption="Preview", use_container_width=False)

    if st.button("🔍 Predict Disease"):
        with st.spinner('Analyzing...'):
            try:
                labels, confidences, results = detect(image)

                if labels == ["No disease detected"]:
                    st.warning("No disease detected.")
                elif labels == ["Error"]:
                    st.error("Error in prediction.")
                else:
                    # Draw boxes on 640x640 resized image
                    image_with_boxes = draw_boxes(image.resize((640, 640)).copy(), results)
                    st.image(image_with_boxes, caption="Detection Result", use_container_width=False)

                gc.collect()

            except Exception as e:
                st.error(f"Error during detection: {e}")
                labels, confidences = ["Error"], []

        if labels:
            log_prediction(labels)

        if labels != ["No disease detected"] and labels != ["Error"]:
            # Count label occurrences
            from collections import Counter
            label_counts = Counter(labels)
            summarized_labels = [f"{label} ({count})" for label, count in label_counts.items()]
            display_labels = ', '.join(summarized_labels)

            report_path = generate_pdf(labels, confidences)
            st.success(f"✅ Detected: {display_labels}")
            st.download_button("📄 Download Report", open(report_path, "rb"), file_name="report.pdf")

            # Email with summarized labels
            subject = "Plant Disease Detection Report"
            body = f"Detected disease(s): {display_labels}"
            mailto_link = f"mailto:expert@agrohelp.org?subject={subject}&body={body.replace(' ', '%20').replace(',', '%2C')}"
            st.markdown(f"📧 [Consult Expert via Email]({mailto_link})")
        else:
            st.info("No downloadable report available.")

# ----------------------------- HISTORY -----------------------------

st.markdown("### 📜 Prediction History")

history = []
if os.path.exists(HISTORY_FILE):
    try:
        with open(HISTORY_FILE, 'r') as f:
            history = json.load(f)
    except:
        history = []

if history:
    for entry in reversed(history[-5:]):
        st.markdown(f"- {entry['timestamp']} - **{', '.join(entry['results'])}**")
else:
    st.info("No prediction history available.")

if st.button("🗑️ Clear History"):
    try:
        os.remove(HISTORY_FILE)
        st.success("History cleared!")
    except Exception as e:
        st.error(f"Error clearing history: {e}")
