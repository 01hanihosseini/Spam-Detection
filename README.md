# Email Spam Intelligence

Spam/ham email classifier on the SpamAssassin corpus: TF-IDF + calibrated LinearSVC, leakage-aware split, cost-based threshold, Streamlit demo and tests.

## Results (test set, threshold 0.80)

| Precision | Recall | F1 | PR-AUC | FP | FN |
|---|---|---|---|---|---|
| 1.000 | 0.931 | 0.964 | 0.999 | 0 | 18 |



## Method

- Labels come from the source folder only; no paths or filter headers are used as features.
- Duplicate emails never cross train, validation and test (`StratifiedGroupKFold`).
- Threshold 0.80 was chosen on validation, where a false positive costs 10x a missed spam.
- The test set was used once, at the end.

## Limitations

- Early-2000s English data: modern and non-English spam are not well covered.
- Mailing-list footers leak the source slightly. Removing them lowers validation F1 by about 1.6 points, so expect F1 near 0.96 or a bit lower in practice.
- hard_ham has only 32 test emails.

## Run

bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py   # trained model included
python -m pytest -q
To retrain, put the SpamAssassin folders (`easy_ham`, easy_ham_2, hard_ham, spam, spam_2`) in `data/raw/, then run:

bash
python -m src.data.make_dataset
python -m src.preprocessing.make_preprocessed
python -m src.data.split
python -m src.models.fit_final
## License

See LICENSE.