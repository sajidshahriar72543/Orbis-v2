# Orbis V2

Orbis V2 segments mycelium colonies in Petri dish photos using OpenCV. Use the Streamlit app to tune detection settings visually, or call the local FastAPI endpoint from the command line to process one or more images with the same detection pipeline.

## What's changed

| Feature | Original implementation | Updated implementation |
| --- | --- | --- |
| Circular dish crop | Fixed, centered circle | Adjust the center and diameter. The preview shows the crop boundary and warns if the detected colony touches it. |
| Batch preview | Previewed the first uploaded image | Select any image in the batch to preview while tuning shared settings. |
| Segmentation export | Colony overlays and area measurements | Also exports full-resolution binary PNG masks and a `mask_index.csv` linking masks to overlays and recording boundary contact. |
| Command-line access | Streamlit interface | The local `POST /segment` endpoint accepts one image or a batch and returns overlays, masks, and area measurements in a ZIP. |

Python bytecode and cache directories are ignored by Git.

## Set up on Windows

Run these commands from the project folder. The first command assumes you already have a Conda environment named `orbis`.

```cmd
conda activate orbis
python -m pip install streamlit streamlit-cropper opencv-python-headless numpy pillow fastapi uvicorn python-multipart
```

## Run the Streamlit app

```cmd
python -m streamlit run orbis_v2.py
```

1. Open [http://localhost:8501](http://localhost:8501) and upload one or more PNG or JPEG images.
2. For a batch, use **Image to preview** to choose an image. Adjust the threshold and dish crop, then check a few other images with the same settings.
3. Click **Process and Download Results**, then **Download Results**. Orbis applies the current settings to the whole batch.

The ZIP includes annotated images, an area CSV, binary masks in `masks/`, and `mask_index.csv`. Each mask has the original image dimensions, with white pixels for the detected colony and black pixels for the background.

## Run the local API

```cmd
python -m uvicorn orbis_api:app --host 127.0.0.1 --port 8000
```

Keep the server running. In a second terminal, run this from the folder containing your images. Replace the example filenames with your own.

```cmd
curl.exe --fail --show-error -F "files=@plate1.jpg" -F "files=@plate2.jpg" "http://127.0.0.1:8000/segment?threshold=130&circular_crop=true&dish_diameter=75" -o orbis-results.zip
```

Use one `-F` argument for a single image. The values in the URL are examples. See the [API docs](http://127.0.0.1:8000/docs) for all settings and defaults.

The API ZIP contains PNG overlays in `overlays/`, binary PNG masks in `masks/`, and `results.csv`. The CSV links each source image to its outputs and records contour area in square pixels and whether the detection touched the dish crop boundary.

## Detection notes

Orbis uses threshold-based segmentation. Lighting, reflections, and faint colony edges can affect the result. Review the overlays and masks before using the area measurements. If you have labeled images, you can compare the exported masks with the reference masks.