# attrition-risk

A small research package for the employee attrition risk study. The notebook stays as the walkthrough. This package holds the parts that should be tested and repeatable.

## What is in it
- `configs/default.yaml` holds every choice that can change a result. The config hash goes into each output.
- `src/attrition/data.py` loads the data, records the file hash and carves out the locked test set first.
- `src/attrition/model.py` builds the pipeline. Every learned step sits inside it.
- `src/attrition/cv.py` runs repeated nested cross-validation (5 x 5 outer, 4 inner).
- `src/attrition/leakage.py` and `tests/` check that nothing is fitted on validation or test rows.
- `src/attrition/calibration.py` has calibration in the large, slope, intercept, ECE and a sigmoid calibrator.
- `src/attrition/conformal.py` has conformal risk control for the flag threshold.
- `src/attrition/stats.py` has the corrected confidence interval, the corrected paired test and the equivalence test.
- `src/attrition/fairness.py` has recall, false positive rate and selection rate by group at a fixed capacity, with a bootstrap gap.
- `src/attrition/cli.py` is the command line entry point.

## Run it
```
make install
make test
attrition --config configs/default.yaml --debug
```
Put the IBM file at `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`. The result goes to `outputs/nested_cv_result.json`.

## Locked environment
`requirements.lock` is produced with `pip freeze > requirements.lock` on the machine that produced the paper results. Commit it with the results.

## Still to move over from the notebook
The policy study and the explanation checks. Move one at a time and add a test with each move.
