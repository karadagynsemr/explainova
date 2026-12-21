# Contributing to Explainova

## Report a reproducible issue

Check existing issues first. Include the Python and package versions, the
selected target and features, the preprocessing settings, and the expected
and observed results. Use a small synthetic example with invented column names.
Keep private records, access tokens and personal file paths out of reports.

## Run the tests

Follow the [installation instructions](README.md#installation). The tests
also run in a minimal virtual environment with the following packages.

```bash
python -m pip install numpy pandas scikit-learn python-docx
python -m unittest discover -s tests -v
```

The tests run locally with synthetic data and an in-memory Word document.
They do not need a Streamlit server or any datasets from `data/raw/`.

## Propose a change

1. Create a branch from the latest `main`. Fork the repository first if needed.
2. For a bug fix, add a small failing test and confirm it passes after the fix.
   For a preprocessing change, check the transformed features, target and audit
   report. For a UI change, include the steps to reproduce it in Streamlit.
3. Run the suite and `git diff --check`. Review the staged diff for unrelated
   files, personal data and generated reports.
4. Open a pull request against `main`. Describe the problem, what changed,
   how you tested it and any limitations. Link a related issue if available.
