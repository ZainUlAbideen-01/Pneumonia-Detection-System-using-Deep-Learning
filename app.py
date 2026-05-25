import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from docx import Document
from docx.shared import Inches
import datetime as dt
import os
import tempfile

# =========================================
# MODEL DEFINITION
# =========================================
class PneumoniaNet(nn.Module):
    def __init__(self, num_classes=2):
        super(PneumoniaNet, self).__init__()
        try:
            self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except:
            self.model = models.resnet18(pretrained=True)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# =========================================
# LOAD MODEL
# =========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PneumoniaNet().to(device)
model_path = "best_model.pth"

model_loaded = False
if os.path.exists(model_path):
    try:
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        model.eval()
        model_loaded = True
    except Exception as e:
        st.error(f"Model failed to load: {e}")
else:
    st.error(f"Model file not found at: {model_path}")

# =========================================
# IMAGE TRANSFORM
# =========================================
transform_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# =========================================
# PREDICTION
# =========================================
def predict(image_pil):
    img = transform_pipeline(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)
        conf, cls = torch.max(probs, dim=1)

    class_idx = int(cls.item())
    class_name = "Pneumonia" if class_idx == 1 else "Normal"
    return class_name, float(conf.item()), class_idx


# =========================================
# REPORT GENERATION (DOCX ONLY)
# =========================================
def generate_report(template_path, name, age, gender, xray_path, label, confidence):

    doc = Document(template_path)

    # Replace placeholders in paragraphs
    for p in doc.paragraphs:
        if "Pname" in p.text:
            p.text = p.text.replace("Pname", name)
        if "Page" in p.text:
            p.text = p.text.replace("Page", str(age))
        if "Pgender" in p.text:
            p.text = p.text.replace("Pgender", gender)
        if "Pdate" in p.text:
            p.text = p.text.replace("Pdate", dt.datetime.now().strftime("%Y-%m-%d"))
        if "Presult" in p.text:
            p.text = p.text.replace("Presult", label)
        if "Pconfidence" in p.text:
            p.text = p.text.replace("Pconfidence", f"{confidence*100:.2f}%")
        if "Pxray" in p.text:
            p.text = ""      # remove placeholder
            run = p.add_run()
            run.add_picture(xray_path, width=Inches(4))

    # Replace placeholders in tables (if template uses tables)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if "Pname" in cell.text:
                    cell.text = cell.text.replace("Pname", name)
                if "Page" in cell.text:
                    cell.text = cell.text.replace("Page", str(age))
                if "Pgender" in cell.text:
                    cell.text = cell.text.replace("Pgender", gender)
                if "Pdate" in cell.text:
                    cell.text = cell.text.replace("Pdate", dt.datetime.now().strftime("%Y-%m-%d"))
                if "Presult" in cell.text:
                    cell.text = cell.text.replace("Presult", label)
                if "Pconfidence" in cell.text:
                    cell.text = cell.text.replace("Pconfidence", f"{confidence*100:.2f}%")

                if "Pxray" in cell.text:
                    cell.text = ""
                    try:
                        cell.add_paragraph().add_run().add_picture(xray_path, width=Inches(2))
                    except:
                        pass

    docx_file = f"Report_{name.replace(' ', '_')}.docx"
    doc.save(docx_file)
    return docx_file


# =========================================
# STREAMLIT UI
# =========================================
st.title("Pneumonia Detection System")

name = st.text_input("Patient Name")
age = st.number_input("Age", min_value=0, max_value=120, value=25)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])
uploaded_image = st.file_uploader("Upload Chest X-ray", type=["png", "jpg", "jpeg"])

xray_image = None
if uploaded_image:
    try:
        xray_image = Image.open(uploaded_image).convert("RGB")
        st.image(xray_image, width=300)
    except:
        st.error("Invalid image file")

# ================================
# ANALYZE BUTTON
# ================================
if st.button("Analyze X-ray"):
    if not name or xray_image is None:
        st.error("Enter patient name and upload an image.")
    elif not model_loaded:
        st.error("Model not loaded.")
    else:
        with st.spinner("Analyzing..."):
            label_str, confidence, class_idx = predict(xray_image)

        st.success(f"Result: {label_str}")
        st.info(f"Confidence: {confidence*100:.2f}%")

        # Save to session_state for later download
        st.session_state["analysis"] = {
            "label": label_str,
            "confidence": confidence,
            "class_idx": class_idx
        }
        st.session_state["xray"] = xray_image


# ================================
# DOWNLOAD REPORT BUTTON
# ================================
if "analysis" in st.session_state:

    label = st.session_state["analysis"]["label"]
    confidence = st.session_state["analysis"]["confidence"]
    class_idx = st.session_state["analysis"]["class_idx"]
    xray_image = st.session_state["xray"]

    template_path = "positive.docx" if class_idx == 1 else "negative.docx"

    if not os.path.exists(template_path):
        st.error(f"Missing template: {template_path}")
    else:
        if st.button("Download Report"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                temp_image_path = tmp.name
                xray_image.save(temp_image_path, format="PNG")

            docx_file = generate_report(
                template_path, name, age, gender, temp_image_path,
                label, confidence
            )

            with open(docx_file, "rb") as f:
                st.download_button("Download DOCX Report", f, file_name=docx_file)
