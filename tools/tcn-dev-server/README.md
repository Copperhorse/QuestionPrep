# tools/tcn-dev-server

A tiny standalone Flask server from early development, for trying the browser stress detector
(`tcn-stress-detector.js`) without the full app. It is **not** part of the product and Flask is not a
project dependency.

```bash
cd tools/tcn-dev-server
uv run --with flask --with flask-cors python app.py     # http://localhost:5000
```

It expects a `templates/interview.html` and a `static/` folder next to `app.py`. `static/` here is a
git-ignored local copy of the ONNX Runtime files (same as `apps/orchestrator/static/js`); the current
templates live in `apps/orchestrator/templates`, so copy one in if you want to use this.
For normal work use the orchestrator app instead.
