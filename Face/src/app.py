import os
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
import shutil

try:
    from .model import load_model
    from .feature_extraction import extract_features
except Exception:
    from model import load_model
    from feature_extraction import extract_features

app = FastAPI(title="Voice Emotion Detection")

BASE_DIR = os.path.dirname(__file__)
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# Load model path from env or default
MODEL_PATH = os.environ.get("VED_MODEL", os.path.join(BASE_DIR, "model.joblib"))
MODEL = None


@app.on_event("startup")
def load_on_startup():
    global MODEL
    if os.path.exists(MODEL_PATH):
        MODEL = load_model(MODEL_PATH)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "model_loaded": MODEL is not None})


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    # Save uploaded file temporarily
    tmp = os.path.join(BASE_DIR, "static", "upload.wav")
    with open(tmp, "wb") as f:
        shutil.copyfileobj(file.file, f)

    if MODEL is None:
        return templates.TemplateResponse("index.html", {"request": request, "error": "No model loaded"})
    try:
        feat = extract_features(tmp)
        clf = MODEL["clf"] if isinstance(MODEL, dict) else MODEL
        pred = clf.predict(feat.reshape(1, -1))[0]
        probs = clf.predict_proba(feat.reshape(1, -1))[0] if hasattr(clf, "predict_proba") else None
        labels = MODEL.get("labels") if isinstance(MODEL, dict) else None
        if labels:
            label = labels[pred]
        else:
            label = str(pred)

        return templates.TemplateResponse("result.html", {"request": request, "label": label, "probs": zip(labels, probs) if probs is not None and labels else None})
    except Exception as e:
        return templates.TemplateResponse("index.html", {"request": request, "error": str(e)})



@app.post("/predict_api")
async def predict_api(file: UploadFile = File(...)):
    """API endpoint that returns JSON prediction for AJAX clients."""
    tmp = os.path.join(BASE_DIR, "static", "upload.wav")
    with open(tmp, "wb") as f:
        shutil.copyfileobj(file.file, f)

    if MODEL is None:
        return JSONResponse({"error": "No model loaded"}, status_code=500)

    try:
        feat = extract_features(tmp)
        clf = MODEL["clf"] if isinstance(MODEL, dict) else MODEL
        pred = int(clf.predict(feat.reshape(1, -1))[0])
        probs = clf.predict_proba(feat.reshape(1, -1))[0].tolist() if hasattr(clf, "predict_proba") else None
        labels = MODEL.get("labels") if isinstance(MODEL, dict) else None
        label = labels[pred] if labels else str(pred)

        out = {"label": label}
        if probs is not None and labels is not None:
            out["probs"] = [{"label": l, "score": float(s)} for l, s in zip(labels, probs)]
        return JSONResponse(out)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
