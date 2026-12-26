# Video Generation App

Flask app for clothing and video edits. Upload a clip and the pipeline can estimate pose, swap faces, change clothing, and remove or replace the background.

A later copy of this work is in [videoapp](https://github.com/Harisharan-nituk/videoapp).

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
python app.py
```

The Flask UI is served by `app.py`. `main.py` is the command-line entry point for the same `VideoGenerator` pipeline.

## Layout

- `app.py` — web server and upload flow
- `main.py` — video generation pipeline
- `utils/` — pose, face swap, clothing, background, and video helpers
- `models/` — pose, face, and segmentation wrappers
- `templates/react/` — optional React screens

## Stack

Python, Flask, OpenCV, MediaPipe
