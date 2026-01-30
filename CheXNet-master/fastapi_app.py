import io
import base64
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
from torchvision import transforms

from model import DenseNet121


# --------- Config ----------
CLASS_NAMES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

N_CLASSES = len(CLASS_NAMES)
MODEL_CHECKPOINT_PATH = "model.pth.tar"


# --------- Device ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------- Model Loading ----------
def load_model() -> torch.nn.Module:
    model = DenseNet121(out_size=N_CLASSES).to(device)

    checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location=device)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

    # remove 'module.' prefix if present (from DataParallel)
    clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    # adapt older DenseNet naming (norm.1 -> norm1, conv.1 -> conv1, etc.) to current torchvision conventions
    adapted_state_dict = {}
    for k, v in clean_state_dict.items():
        new_key = (
            k.replace("norm.1", "norm1")
            .replace("norm.2", "norm2")
            .replace("conv.1", "conv1")
            .replace("conv.2", "conv2")
        )
        adapted_state_dict[new_key] = v

    # load with strict=False to tolerate any non-critical leftover mismatches
    model.load_state_dict(adapted_state_dict, strict=False)
    model.eval()
    return model


model = load_model()


# --------- Preprocessing ----------
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def _preprocess(image: Image.Image) -> Tuple[Image.Image, torch.Tensor]:
    """
    Returns the resized RGB image (224x224) and the normalized tensor [1,3,224,224].
    """
    img = image.convert("RGB").resize((224, 224), resample=Image.BILINEAR)
    tensor = transform(img).unsqueeze(0).to(device)
    return img, tensor


def _forward_logits_and_probs(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward pass that returns:
    - features: [1, C, H, W] feature maps used for Grad-CAM
    - logits:   [1, 14] pre-sigmoid logits
    - probs:    [1, 14] sigmoid probabilities

    We compute logits manually because the repo model includes Sigmoid inside the classifier.
    """
    # DenseNet backbone
    features = model.densenet121.features(x)  # [N, 1024, 7, 7] for DenseNet121
    if torch.is_grad_enabled():
        features.retain_grad()

    out = F.relu(features, inplace=False)
    out = F.adaptive_avg_pool2d(out, (1, 1)).view(out.size(0), -1)

    # classifier is Sequential([Linear, Sigmoid]) in this repo
    linear = model.densenet121.classifier[0]
    logits = linear(out)
    probs = torch.sigmoid(logits)
    return features, logits, probs


def _gradcam_overlay_png_base64(
    resized_rgb_image: Image.Image,
    x: torch.Tensor,
    class_index: int,
    alpha_max: int = 180,
) -> str:
    """
    Computes a Grad-CAM overlay image for a given class index and returns base64 PNG (no data: prefix).
    """
    if class_index < 0 or class_index >= N_CLASSES:
        raise ValueError("class_index out of range")

    model.zero_grad(set_to_none=True)
    features, logits, _probs = _forward_logits_and_probs(x)

    score = logits[0, class_index]
    score.backward()

    grads = features.grad  # [1, C, H, W]
    if grads is None:
        raise RuntimeError("Grad-CAM failed: gradients were not populated.")

    weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
    cam = (weights * features).sum(dim=1)  # [1, H, W]
    cam = F.relu(cam)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.squeeze(0).detach().cpu().numpy()  # [H,W], 0..1

    # Upscale cam to 224x224 and create a red alpha overlay.
    cam_u8 = (cam_np * 255.0).astype(np.uint8)
    cam_img = Image.fromarray(cam_u8, mode="L").resize(resized_rgb_image.size, resample=Image.BILINEAR)
    cam_arr = np.array(cam_img, dtype=np.uint8)

    base_rgba = resized_rgb_image.convert("RGBA")
    overlay = np.zeros((base_rgba.height, base_rgba.width, 4), dtype=np.uint8)
    overlay[..., 0] = 255  # red
    overlay[..., 3] = (cam_arr.astype(np.float32) / 255.0 * float(alpha_max)).astype(np.uint8)
    overlay_img = Image.fromarray(overlay, mode="RGBA")

    blended = Image.alpha_composite(base_rgba, overlay_img)

    buff = io.BytesIO()
    blended.save(buff, format="PNG")
    return base64.b64encode(buff.getvalue()).decode("ascii")


# --------- FastAPI App ----------
app = FastAPI(
    title="CheXNet Inference API",
    description=(
        "Educational FastAPI wrapper around CheXNet, exposing 14 thoracic disease "
        "probabilities and a Grad-CAM heatmap for an input chest X-ray image. "
        "Not for clinical or diagnostic use."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "device": str(device),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    heatmap_class: Optional[str] = None,
    top_k: int = 5,
) -> JSONResponse:
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPEG or PNG chest X-ray image.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=400, detail="Could not read image file."
        ) from exc

    t0 = time.perf_counter()
    resized_img, x = _preprocess(image)

    with torch.no_grad():
        _features, _logits, probs = _forward_logits_and_probs(x)
        probs_1d = probs[0].detach().cpu().numpy().astype(np.float32)

    probabilities: Dict[str, float] = {CLASS_NAMES[i]: float(probs_1d[i]) for i in range(N_CLASSES)}

    # top-k
    k = int(max(1, min(N_CLASSES, top_k)))
    top_indices = probs_1d.argsort()[::-1][:k]
    topk = [{"class_name": CLASS_NAMES[int(i)], "probability": float(probs_1d[int(i)])} for i in top_indices]

    # choose heatmap class
    if heatmap_class is not None:
        if heatmap_class not in CLASS_NAMES:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown heatmap_class '{heatmap_class}'. Must be one of: {', '.join(CLASS_NAMES)}",
            )
        heatmap_index = CLASS_NAMES.index(heatmap_class)
    else:
        heatmap_index = int(top_indices[0])

    # Grad-CAM needs gradients enabled.
    with torch.enable_grad():
        heatmap_png_b64 = _gradcam_overlay_png_base64(resized_img, x, heatmap_index)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # include pneumonia probability for convenience
    pneumonia_prob = probabilities.get("Pneumonia", 0.0)

    return JSONResponse(
        {
            "class_names": CLASS_NAMES,
            "probabilities": probabilities,
            "topk": topk,
            "heatmap": {
                "class_name": CLASS_NAMES[heatmap_index],
                "mime": "image/png",
                "image_base64": heatmap_png_b64,
            },
            "pneumonia_probability": pneumonia_prob,
            "device": str(device),
            "inference_ms": elapsed_ms,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=True)


