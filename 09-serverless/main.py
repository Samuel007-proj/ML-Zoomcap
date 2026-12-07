"""
Clothing classifier — Vercel Python Function (Flask).

Port of the ML Zoomcamp 09-serverless workshop deployment
(lambda_function.py + Dockerfile on AWS Lambda) to Vercel.

What stayed the same:
  - the ONNX model (input name 'input', output name 'output')
  - the preprocessing (resize 224x224 -> /255 -> ImageNet mean/std -> NHWC -> NCHW)
  - the 10 clothing classes and the raw-logit predictions dict

What changed:
  - lambda_handler(event, context)  ->  Flask routes (POST /api/predict)
  - Dockerfile                      ->  not needed: Vercel builds from requirements.txt
  - accepts both {"url": ...} and {"image": "<base64>"} payloads
"""

import base64
import os
from io import BytesIO
from pathlib import Path
from urllib import request as urlrequest
from urllib.error import URLError

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = os.getenv("MODEL_NAME", "clothing_classifier_mobilenet_v2.onnx")
MODEL_PATH = Path(__file__).resolve().parent / MODEL_NAME
TARGET_SIZE = (224, 224)

# Same ImageNet statistics used during training
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

CLASSES = [
    "dress",
    "hat",
    "longsleeve",
    "outwear",
    "pants",
    "shirt",
    "shoes",
    "shorts",
    "skirt",
    "t-shirt",
]

app = Flask(__name__)

# ---------------------------------------------------------------------------
# ONNX session
# Created lazily on the first request and reused while the instance stays warm.
# ---------------------------------------------------------------------------

_session = None


def get_session():
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model file not found: {MODEL_PATH.name} "
                f"(looked in {MODEL_PATH.parent}). "
                "Download clothing_classifier_mobilenet_v2.onnx from Colab into the "
                "project root, or set the MODEL_NAME environment variable."
            )
        _session = ort.InferenceSession(
            str(MODEL_PATH), providers=["CPUExecutionProvider"]
        )
    return _session


# ---------------------------------------------------------------------------
# Image loading and preprocessing
# Ported 1:1 from lambda_function.py (keras_image_helper -> plain PIL/numpy).
# ---------------------------------------------------------------------------


def download_image(url):
    req = urlrequest.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (clothing-classifier)"}
    )
    with urlrequest.urlopen(req, timeout=10) as resp:
        buffer = resp.read()
    return Image.open(BytesIO(buffer))


def decode_base64_image(b64_string):
    if b64_string.startswith("data:"):
        # strip a data URI prefix like "data:image/jpeg;base64,"
        b64_string = b64_string.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(b64_string)))


def prepare_image(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img.resize(TARGET_SIZE)  # PIL default filter, same as keras_image_helper


def preprocess(img):
    X = np.asarray(prepare_image(img), dtype=np.float32)  # (224, 224, 3), 0-255
    X = X / 255.0
    X = X.transpose(2, 0, 1)[np.newaxis, ...]  # NHWC -> NCHW: (1, 3, 224, 224)
    X = (X - MEAN) / STD
    return X.astype(np.float32)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def predict(img):
    session = get_session()
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    X = preprocess(img)
    logits = session.run([output_name], {input_name: X})[0][0]
    probs = softmax(logits)
    best = int(np.argmax(probs))

    return {
        # raw logits — exactly what lambda_function.py returned
        "predictions": dict(zip(CLASSES, logits.tolist())),
        # softmax probabilities — handy for UIs and threshold checks
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "top": {"class": CLASSES[best], "probability": round(float(probs[best]), 4)},
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def index():
    return TEST_PAGE


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_name": MODEL_NAME,
            "model_loaded": MODEL_PATH.exists(),
            "classes": CLASSES,
        }
    )


@app.post("/api/predict")
def predict_route():
    data = request.get_json(force=True, silent=True) or {}

    try:
        if data.get("image"):
            img = decode_base64_image(data["image"])
        elif data.get("url"):
            img = download_image(data["url"])
        else:
            return (
                jsonify(
                    {
                        "error": 'Send JSON with either "url": "<image url>" '
                        'or "image": "<base64 string>".'
                    }
                ),
                400,
            )

        return jsonify(predict(img))

    except (ValueError, OSError) as e:
        # ValueError covers bad base64 / data URIs,
        # URLError (subclass of OSError) covers failed downloads
        return jsonify({"error": f"Could not load image: {e}"}), 400
    except RuntimeError as e:
        # model file missing
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 400


# ---------------------------------------------------------------------------
# Browser test page (served at "/")
# ---------------------------------------------------------------------------

TEST_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Clothing Classifier</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
         background: #0b0e14; color: #e6e6e6; margin: 0; padding: 40px 16px; }
  .wrap { max-width: 720px; margin: 0 auto; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .sub { color: #8b93a7; font-size: 14px; margin-bottom: 24px; }
  .card { background: #131822; border: 1px solid #232b3b; border-radius: 12px;
          padding: 20px; margin-bottom: 16px; }
  label { display: block; font-size: 13px; color: #8b93a7; margin: 0 0 8px; }
  input[type=text] { width: 100%; padding: 10px 12px; border-radius: 8px;
                     border: 1px solid #2a3347; background: #0b0e14;
                     color: #e6e6e6; font-size: 14px; }
  button { background: #2563eb; border: 0; color: white; padding: 10px 16px;
           border-radius: 8px; font-size: 14px; cursor: pointer; margin-top: 12px; }
  button:disabled { opacity: .5; cursor: default; }
  button.ghost { background: transparent; border: 1px solid #2a3347; color: #e6e6e6; }
  .drop { border: 1px dashed #2a3347; border-radius: 8px; padding: 18px;
          text-align: center; color: #8b93a7; font-size: 13px; cursor: pointer; }
  .drop.hover { border-color: #2563eb; color: #cbd5f5; }
  .top { font-size: 26px; margin: 4px 0 2px; }
  .prob { color: #8b93a7; font-size: 14px; margin-bottom: 16px; }
  .bar-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: 13px; }
  .bar-name { width: 100px; color: #aab3c5; }
  .bar-track { flex: 1; background: #1a2130; border-radius: 4px; height: 10px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #2563eb, #60a5fa); border-radius: 4px; }
  .bar-val { width: 56px; text-align: right; color: #8b93a7; }
  pre { background: #0b0e14; border: 1px solid #232b3b; border-radius: 8px; padding: 12px;
        font-size: 12px; overflow: auto; max-height: 260px; }
  .err { color: #f87171; font-size: 14px; }
  .hidden { display: none; }
  img.preview { max-width: 140px; max-height: 140px; border-radius: 8px;
                border: 1px solid #232b3b; display: block; margin-top: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Clothing Classifier</h1>
  <div class="sub">MobileNetV2 + ONNX &middot; Vercel Python Function</div>

  <div class="card">
    <div class="drop" id="drop">Click to choose an image, or drag &amp; drop it here</div>
    <input type="file" id="file" accept="image/*" class="hidden">
    <img id="preview" class="preview hidden" alt="preview">
    <button id="btnFile" disabled>Predict this file</button>
  </div>

  <div class="card">
    <label for="url">&hellip;or classify an image by URL</label>
    <input type="text" id="url" placeholder="http://bit.ly/mlbookcamp-pants">
    <button id="btnUrl" class="ghost">Predict URL</button>
  </div>

  <div class="card hidden" id="result">
    <div class="sub" style="margin-bottom:8px">Result</div>
    <div class="top" id="topClass"></div>
    <div class="prob" id="topProb"></div>
    <div id="bars"></div>
    <pre id="json"></pre>
  </div>

  <div class="err" id="error"></div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const fileInput = $('file'), drop = $('drop'), preview = $('preview');
let base64 = null;

drop.onclick = () => fileInput.click();
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('hover'); };
drop.ondragleave = () => drop.classList.remove('hover');
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('hover');
  if (e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]); };
fileInput.onchange = () => { if (fileInput.files[0]) readFile(fileInput.files[0]); };

function readFile(f) {
  const r = new FileReader();
  r.onload = () => { base64 = r.result; preview.src = base64;
    preview.classList.remove('hidden'); $('btnFile').disabled = false; };
  r.readAsDataURL(f);
}

$('btnUrl').onclick = () => predict({ url: $('url').value.trim() });
$('btnFile').onclick = () => predict({ image: base64 });

async function predict(payload) {
  setError(''); $('result').classList.add('hidden');
  $('btnFile').disabled = true; $('btnUrl').disabled = true;
  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || resp.statusText);
    render(data);
  } catch (e) { setError(e.message); }
  $('btnFile').disabled = !base64; $('btnUrl').disabled = false;
}

function render(data) {
  $('topClass').textContent = data.top.class;
  $('topProb').textContent = (data.top.probability * 100).toFixed(1) + '% confidence';
  const rows = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  $('bars').innerHTML = rows.map(([name, p]) =>
    '<div class="bar-row"><div class="bar-name">' + name + '</div>' +
    '<div class="bar-track"><div class="bar-fill" style="width:' +
    (p * 100).toFixed(1) + '%"></div></div>' +
    '<div class="bar-val">' + (p * 100).toFixed(1) + '%</div></div>'
  ).join('');
  $('json').textContent = JSON.stringify(data, null, 2);
  $('result').classList.remove('hidden');
}

function setError(msg) { $('error').textContent = msg ? 'Error: ' + msg : ''; }
</script>
</body>
</html>
"""
