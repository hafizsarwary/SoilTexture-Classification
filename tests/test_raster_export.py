"""Check export georeferencing with synthetic rasters and test-only classifiers."""
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import rasterio
from sklearn.dummy import DummyClassifier


@pytest.mark.parametrize("sensor,bands,border,index", [
    ("Sentinel-2", 13, 34, "NDVI_S2"), ("Landsat-9", 10, 12, "NDVI_L9")])
def test_cropped_export_keeps_translated_transform(tmp_path, sensor, bands, border, index):
    root = Path(__file__).resolve().parents[1]
    image = "Sentinel2_Bands_and_Indices.tif" if sensor == "Sentinel-2" else "Landsat9_Bands_and_Indices.tif"
    transform = rasterio.Affine(30, 2, 500000, 3, -30, 3900000)
    with rasterio.open(tmp_path / image, "w", driver="GTiff", width=90, height=90,
                       count=bands, dtype="float32", crs="EPSG:32639", transform=transform) as dst:
        dst.write(np.ones((bands, 90, 90), dtype="float32"))
    model = DummyClassifier(strategy="constant", constant=0).fit(pd.DataFrame({index: [0., 1.]}), [0, 0])
    for target in ["clay_0_5", "clay_5_15", "sand_0_5", "sand_5_15"]:
        prefix = target.split("_")[0]
        with (tmp_path / f"{prefix}_model_{target}.pkl").open("wb") as handle:
            pickle.dump({"model": model, "features": [index]}, handle)
    script = next((root / sensor).glob("5-*.py"))
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True,
                            env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    outputs = list(tmp_path.glob("classified_soil_map*.tif"))
    assert len(outputs) == 2
    for output in outputs:
        with rasterio.open(output) as ds:
            assert ds.shape == (90 - 2 * border, 90 - 2 * border)
            assert ds.transform == transform * rasterio.Affine.translation(border, border)
            assert ds.crs == rasterio.crs.CRS.from_epsg(32639)
