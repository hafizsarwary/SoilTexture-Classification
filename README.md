# Soil texture indicators from Sentinel-2 and Landsat-9

A Master's course project at Politecnico di Milano, studying satellite features and soil clay/sand indicators in Semnan Province, Iran. The repository contains training tables, Python scripts, saved models and example raster outputs.

## Method

The scripts compare Random Forest and SVM classifiers using spectral bands and vegetation indices. Labels indicate whether a clay or sand fraction is above its dataset median at two soil depths. These are exploratory binary targets, not a complete soil-texture classification system.

`Other/SoilGrids_Points.csv` supplies the soil reference points described in the original project. SoilGrids-derived reference values should not be presented as independent field measurements without supporting provenance.

## Run the Random Forest workflow

Use Python 3.11 or later. Install the dependencies with `pip install -r requirements.txt`.

The folders are `Sentinel-2/`, `Landsat-9/` and `feature_importance_plots/`. Run each numbered script from its sensor folder because input paths are relative to that folder. The `3-1` scripts train the Random Forest models and save feature-importance figures. Script `5` reads the corresponding band/index raster and the four model files.

Run training in a separate working copy if you want to preserve the original saved models and figures. Pickle models depend on their training environment; retraining is preferable to loading an old model into a different scikit-learn version.

To rerun the corrected Random Forest evaluation without replacing the archived models or figures:

```sh
python scripts/evaluate_random_cv.py --sensor both --output outputs/corrected-cv
```

This writes logs, newly fitted models, figures and `metrics.json` files in separate output folders. Install the dependencies in the same environment used to launch the command.

## Evaluation and corrections

SMOTE now runs separately inside each training fold. Test folds keep their original observations. Exported models are refitted on all available training rows after cross-validation, rather than saving the last fold's estimator. Cropped raster exports now retain the translated georeferencing transform.

The evaluation remains shuffled stratified cross-validation. Nearby points can be spatially dependent, and the feature choices were made during project exploration. These results do not establish performance in independent regions. Spatially separated validation and a fully recorded feature-selection procedure remain further work.

Existing committed models, maps and importance figures are historical project outputs; changing the code does not retroactively regenerate them. The prediction script's combined display gives sand priority when both binary classifiers predict the high-fraction class. This display rule should not be interpreted as a standard soil-texture taxonomy.

## Credits and use

Authors: Hafizullah Sarwary and Ali Moeinkhah. Supervision: Prof. Mariagrazia Fugini and Prof. Giovanna Venuti, Politecnico di Milano, MSc Geoinformatics Engineering.

The original project permits academic verification and evaluation only; redistribution or commercial use is not permitted. Dataset rights and source licences still apply.

## Export checks

`pip install pytest` then `python -m pytest -q` checks both prediction scripts with synthetic rasters and test-only classifiers, including rotated transforms. On Windows, an inherited `PROJ_LIB` or `PROJ_DATA` from another GIS installation can select an incompatible projection database; use the virtual environment's projection data when this occurs.
