# Corrected Random Forest evaluation

These JSON files record a rerun of the two `3-1` Random Forest scripts on the included sensor CSVs. Each target has five accuracy and kappa values and an accumulated confusion matrix. The test folds contain the original observations; SMOTE is fitted inside training folds.

Input hashes and package versions are included. Run `python scripts/evaluate_random_cv.py` from the repository root to produce the same type of report in a separate output folder. Newly trained models and figures were kept outside the archived project folders during this check.

This is shuffled stratified cross-validation, not independent spatial validation. Feature selection and dataset-median targets were retained. These results should not be used as evidence of generalisation to another region. The original committed pickle models and maps have not been replaced by this rerun.
