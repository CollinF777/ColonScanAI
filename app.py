import os

import numpy as np
import torch
import gradio as gr
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

import config
from data import eval_transform
from model import build_model, build_comparison_model, COMPARISON_NAMES

# display name -> (arch key, weights file)
# same list as the training pipeline so the GUI always shows every model main.py compares
MODELS = {"ResNet18 (ours)": ("resnet18", config.MODEL_SAVE_PATH)}
for _arch in config.COMPARISON_MODELS:
    MODELS[COMPARISON_NAMES[_arch]] = (_arch, config.comparison_weights_path(_arch))

# class order matches config.CLASSES (0 = benign, 1 = cancerous)
DISPLAY_NAMES = {"colon_n": "Benign", "colon_aca": "Adenocarcinoma (cancerous)"}

# builds every model that has a saved weights file and makes a list of those skipped
def load_models():
    loaded, missing = {}, []
    for name, (arch, weights_path) in MODELS.items():
        if not os.path.exists(weights_path):
            missing.append(f"{name} ({weights_path})")
            continue

        if arch == "resnet18":
            model = build_model(num_classes=len(config.CLASSES), freeze_backbone=True)
            target_layer = model.layer4[-1]
        else:
            model, _, target_layer = build_comparison_model(arch, num_classes=len(config.CLASSES))

        model.load_state_dict(torch.load(weights_path, map_location=config.DEVICE))
        model.eval()
        # target_layer is the last convolutional block, this is what the heatmap is built from
        loaded[name] = (model, GradCAM(model=model, target_layers=[target_layer]))
        print(f"Loaded {name} from {weights_path}")
    return loaded, missing

LOADED, MISSING = load_models()
MODEL_NAMES = list(MODELS) # keeps the column order fixed even if one is missing

# Returns ({class label: probability}, gradcam overlay) for one model
def predict_one(model, cam, image):
    input_tensor = eval_transform(image).unsqueeze(0).to(config.DEVICE)
    # backbone is frozen so the input needs gradients for gradcam to work (same as gradcam.py)
    input_tensor.requires_grad_(True)

    with torch.no_grad():
        probs = torch.softmax(model(input_tensor), dim=1)[0]
    # targets=None makes gradcam explain whichever class the model predicted
    heatmap = cam(input_tensor=input_tensor, targets=None)[0, :]

    rgb = np.array(image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))).astype(np.float32) / 255.0
    overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)

    scores = {DISPLAY_NAMES[c]: float(probs[i]) for i, c in enumerate(config.CLASSES)}
    return scores, overlay

# gradio callback
def analyze(pil_image):
    outputs = []
    if pil_image is None:
        return [None] * (2 * len(MODEL_NAMES))
    image = pil_image.convert("RGB")
    for name in MODEL_NAMES:
        if name not in LOADED:
            outputs += [None, None]
            continue
        model, cam = LOADED[name]
        scores, overlay = predict_one(model, cam, image)
        outputs += [scores, overlay]
    return outputs

def build_ui():
    with gr.Blocks(title="ColonScanAI") as demo:
        gr.Markdown(
            "# ColonScanAI\n"
            "Upload a colon tissue histopathology image (LC25000 style). Each model predicts benign vs. "
            "adenocarcinoma and shows a Grad-CAM heatmap of the regions that drove its prediction.\n\n"
            "*Student/educational project, not a medical device. The models only know these two classes, "
            "so any image you upload will get one of them as an answer.*"
        )
        if MISSING:
            gr.Markdown("**Skipped (weights not found):** " + ", ".join(MISSING))

        with gr.Row():
            image_in = gr.Image(type="pil", label="Histopathology image (analysis runs automatically on upload)", height=320)

        outputs = []
        with gr.Row():
            for name in MODEL_NAMES:
                with gr.Column():
                    gr.Markdown(f"### {name}")
                    outputs.append(gr.Label(label="Prediction", num_top_classes=2))
                    outputs.append(gr.Image(label="Grad-CAM", height=320))
        image_in.change(analyze, inputs=image_in, outputs=outputs)
    return demo

if __name__ == "__main__":
    if not LOADED:
        raise SystemExit("No trained weights found. Run main first to train save the models.")
    build_ui().launch()