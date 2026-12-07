# Clothing Classifier on Vercel — Python Serverless

Port of the ML Zoomcamp `09-serverless` workshop deployment (AWS Lambda + Docker) to
**Vercel Python Functions**. Same ONNX model, same preprocessing, same 10 classes —
**no Docker, no ECR, no Lambda needed.**

## What changed vs the AWS version

| AWS (workshop) | Vercel (this project) |
| --- | --- |
| `lambda_function.py` with `lambda_handler(event, context)` | `main.py` — a Flask app (Vercel detects `app` automatically) |
| `Dockerfile` (`public.ecr.aws/lambda/python:3.13`) | Not needed — Vercel builds from `requirements.txt` |
| ECR registry + Lambda console + function URL | GitHub push → import on `vercel.com` → live URL |
| `event["url"]` payload | `POST /api/predict` with JSON `{"url": ...}` **or** `{"image": "<base64>"}` |
| `MODEL_NAME` env var | Same `MODEL_NAME` env var (optional, defaults to `clothing_classifier_mobilenet_v2.onnx`) |
| `keras_image_helper` preprocessing | Identical math reimplemented with PIL + numpy (see note at the bottom) |

## Project structure

```
clothing-classifier-vercel/
├── main.py                                  # Flask app: test page + /api/health + /api/predict
├── requirements.txt                         # flask, gunicorn, onnxruntime, numpy, pillow
├── .python-version                          # pins Python 3.13 (same as your Colab / Docker image)
├── .gitignore
├── local_run.py                             # optional: run the same app on your laptop
├── client_test.py                           # optional: command-line tester
└── clothing_classifier_mobilenet_v2.onnx    # <-- ADD THIS (your Colab export, ~14 MB)
```

## Step 1 — Add your model

Download `clothing_classifier_mobilenet_v2.onnx` from your Colab session
(left sidebar → Files → right-click → Download) and put it in this folder,
next to `main.py`.

If you renamed the file, either rename it back or set the `MODEL_NAME`
environment variable in Vercel (Project → Settings → Environment Variables).

The ONNX model expects: input name `input`, shape `(batch, 3, 224, 224)`,
output name `output` — exactly what your `torch.onnx.export` produced.

## Step 2 — Test locally (optional but recommended)

```bash
cd clothing-classifier-vercel
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python local_run.py
```

Open http://127.0.0.1:5000 — the same test page you will get on Vercel.
Or from the command line:

```bash
python client_test.py http://127.0.0.1:5000 --url http://bit.ly/mlbookcamp-pants
python client_test.py http://127.0.0.1:5000 --image some_tshirt.jpg
```

## Step 3 — Deploy via GitHub

1. **Create a GitHub repo** and push everything (the 14 MB model is fine to
   commit — GitHub's per-file limit is 100 MB):

   ```bash
   git init
   git add .
   git commit -m "Clothing classifier on Vercel"
   git branch -M main
   git remote add origin https://github.com/<you>/clothing-classifier-vercel.git
   git push -u origin main
   ```

2. **Import on Vercel**: go to [vercel.com/new](https://vercel.com/new) →
   *Import Git Repository* → pick the repo → **Deploy**.
   - Framework Preset: leave as detected (Other). Build/output settings stay empty.
   - Vercel detects `main.py` + `requirements.txt` and builds the Python
     function automatically (no `vercel.json` required).

3. **Done** — your API is live at something like
   `https://clothing-classifier-vercel.vercel.app`.
   Every later `git push` redeploys automatically.

> Alternative without GitHub: `npm i -g vercel`, then run `vercel` inside the
> project folder and follow the prompts (`vercel --prod` to deploy to the
> production URL). The dashboard is still useful for logs and env vars.

## Step 4 — Use the API

**Browser test page** — open `https://<your-app>.vercel.app/`, drop an image or
paste a URL, click predict.

**Health check**

```
GET /api/health
```

**Predict**

```bash
# from an image URL (same payload style as your lambda_function.py)
curl -X POST https://<your-app>.vercel.app/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"url": "http://bit.ly/mlbookcamp-pants"}'

# from a local file as base64
IMAGE_B64=$(base64 -w0 tshirt.jpg)
curl -X POST https://<your-app>.vercel.app/api/predict \
  -H 'Content-Type: application/json' \
  -d "{\"image\": \"$IMAGE_B64\"}"
```

**Response**

```json
{
  "predictions": {
    "dress": -2.31, "hat": -1.02, "longsleeve": 0.44, "outwear": -0.87,
    "pants": 4.12, "shirt": -0.55, "shoes": -2.10, "shorts": -1.33,
    "skirt": -2.98, "t-shirt": -1.76
  },
  "probabilities": {
    "dress": 0.0022, "hat": 0.0803, "longsleeve": 0.3443, "outwear": 0.0926,
    "pants": 0.4121, "shirt": 0.1287, "shoes": 0.0273, "shorts": 0.0586,
    "skirt": 0.0112, "t-shirt": 0.0387
  },
  "top": { "class": "pants", "probability": 0.4121 }
}
```

- `predictions` — raw logits, the exact dict your `lambda_function.py` returned.
- `probabilities` — softmax over the logits (sums to 1).
- `top` — the winning class and its probability.

## Limits to know about

| Limit | Value | Impact here |
| --- | --- | --- |
| Request body size | 4.5 MB | base64 inflates files by ~33% → keep uploaded images ≤ ~3 MB |
| Function bundle (Python) | 500 MB uncompressed | onnxruntime + numpy + pillow + model ≈ 120 MB — plenty of room |
| Memory (Hobby plan) | 2 GB default | MobileNetV2 inference uses ~500 MB |
| Max duration | 300 s default | Inference takes < 1 s |
| Cold start | — | First request after idle: ~2–5 s (imports onnxruntime + loads model), then fast |

## Troubleshooting

- **"Model file not found" in the response or logs** — the `.onnx` file is not
  committed or has a different name. Check the repo root, or set `MODEL_NAME`
  in Vercel's environment variables. Runtime logs: Vercel dashboard → your
  project → *Logs*.
- **Slow first request after idle** — that's the cold start; normal for
  serverless. Vercel keeps the instance warm while traffic continues.
- **`413` / payload too large** — resize/compress the image before base64
  encoding (the 4.5 MB body limit includes the base64 overhead).
- **Wrong Python version errors** — `.python-version` pins 3.13 to match your
  Colab training environment. Delete the file to fall back to Vercel's default.
- **Checking the model is loaded** — visit `/api/health`; it reports
  `model_loaded: true` and the class list.

## Preprocessing equivalence note

Your `lambda_function.py` used `keras_image_helper.create_preprocessor` with
your `preprocess_pytorch_style` function. `main.py` reproduces the identical
math without that dependency:

1. `Image.open` → `convert("RGB")` → `resize((224, 224))` — same PIL default
   filter `keras_image_helper` uses internally,
2. `np.float32` array, values 0–255,
3. `X / 255.0`,
4. transpose NHWC → NCHW `(1, 3, 224, 224)`,
5. subtract mean `(0.485, 0.456, 0.406)`, divide by std `(0.229, 0.224, 0.225)`
   per channel.

So predictions on the same image match the Lambda version (up to float
rounding).
