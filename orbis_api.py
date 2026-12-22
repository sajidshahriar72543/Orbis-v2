import csv
from io import BytesIO, StringIO
from ntpath import basename
from typing import Annotated
from zipfile import ZipFile

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from orbis_v2 import apply_normalization, decode_image_bytes, encode_image_bytes, process_image

app = FastAPI(title="Orbis V2 API")


def read_image(upload: UploadFile, name: str):
    upload.file.seek(0)
    try:
        return decode_image_bytes(upload.file.read(), name)
    except (ValueError, cv2.error) as exc:
        raise HTTPException(422, f"Could not decode image: {name}") from exc


@app.post("/segment")
def segment(
    files: Annotated[list[UploadFile], File()],
    threshold: Annotated[int, Query(ge=0, le=255)] = 127,
    contrast: Annotated[float, Query(ge=1, le=3)] = 1.0,
    zoom: Annotated[float, Query(ge=1, le=5)] = 1.0,
    circular_crop: bool = False,
    dish_x: Annotated[int, Query(ge=0, le=100)] = 50,
    dish_y: Annotated[int, Query(ge=0, le=100)] = 50,
    dish_diameter: Annotated[int, Query(ge=5, le=100)] = 100,
    single_colony: bool = False,
    invert: bool = False,
    noise: Annotated[int, Query(ge=0, le=15)] = 0,
    hole_fill: Annotated[int, Query(ge=0, le=50)] = 0,
    background_subtraction: bool = False,
    background_kernel: Annotated[int, Query(ge=1, le=101)] = 1,
    normalize_brightness: bool = True,
):
    settings = {
        "zoom": zoom,
        "contrast": contrast,
        "circular_crop": circular_crop,
        "dish_x": dish_x,
        "dish_y": dish_y,
        "dish_radius": dish_diameter,
        "th_val": threshold,
        "single": single_colony,
        "invert": invert,
        "noise": noise,
        "hole_fill": hole_fill,
        "bg_sub": background_subtraction,
        "bg_ks": background_kernel,
    }

    names = [basename(upload.filename or "") or "image" for upload in files]
    means = []
    if normalize_brightness:
        for upload, name in zip(files, names):
            image = read_image(upload, name)
            means.append(float(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).mean()))
        batch_mean = sum(means) / len(means)

    output = BytesIO()
    index_csv = StringIO(newline="")
    writer = csv.writer(index_csv)
    writer.writerow([
        "source_file", "overlay_file", "mask_file", "area_px2", "touches_dish_boundary",
    ])

    with ZipFile(output, "w") as archive:
        for index, (upload, name) in enumerate(zip(files, names)):
            image = read_image(upload, name)
            if min(image.shape[:2]) < zoom:
                raise HTTPException(422, f"Zoom is too high for image dimensions: {name}")
            if normalize_brightness:
                image = apply_normalization(image, batch_mean / (means[index] + 1e-6))

            overlay, area, mask, _, touches_boundary = process_image(image, settings)
            overlay_bytes, _ = encode_image_bytes(overlay, "overlay.png")
            encoded, mask_png = cv2.imencode(".png", mask)
            if not encoded:
                raise HTTPException(500, f"Could not encode mask: {name}")

            overlay_path = f"overlays/{index + 1:04d}.png"
            mask_path = f"masks/{index + 1:04d}.png"
            archive.writestr(overlay_path, overlay_bytes)
            archive.writestr(mask_path, mask_png.tobytes())
            writer.writerow([name, overlay_path, mask_path, area, touches_boundary])

        archive.writestr("results.csv", index_csv.getvalue())

    return Response(
        content=output.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="orbis-results.zip"'},
    )