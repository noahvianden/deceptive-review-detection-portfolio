# Raw-Text Experiment Summary

## Datasets

- Primary dataset: DIFrauD product_reviews from Hugging Face (`difraud/difraud`)
- Primary rows: train=16776, validation=2097, test=2098
- External transfer dataset: debojit01/fake-review-dataset (`debojit01/fake-review-dataset`)
- External sampled rows: 6000

## Validation Ranking

| Rank | Model | F1 | Accuracy | AP | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| 1 | Raw-Text Hybrid Linear SVM | 0.6604 | 0.6557 | 0.7285 | 0.7324 |
| 2 | Lemma + POS + Style Logistic Regression | 0.6542 | 0.6557 | 0.7213 | 0.7209 |
| 3 | Stacked Raw-Text Ensemble | 0.6538 | 0.6581 | 0.7381 | 0.7352 |
| 4 | Latent Semantic Logistic Regression | 0.6396 | 0.6490 | 0.6957 | 0.7044 |
| 5 | Word + Character Linear SVM | 0.6371 | 0.6328 | 0.7084 | 0.6986 |

## Champion Selection

- Validation champion: Raw-Text Hybrid Linear SVM
- Model key: `raw_text_hybrid_svm`
- Description: Fuses lexical, character, lemma, POS, and stylometric branches into a single wide-margin classifier.

## Locked Test Result

- Accuracy: 0.6730
- Balanced accuracy: 0.6730
- Precision (deceptive): 0.6760
- Recall (deceptive): 0.6657
- F1 (deceptive): 0.6708
- Average precision: 0.7140
- ROC AUC: 0.7288
- Brier score: 0.2929

## External Transfer Result

- Dataset: debojit_fake_review_dataset
- Accuracy: 0.5868
- F1 (deceptive): 0.5263
- Average precision: 0.6120
- ROC AUC: 0.6342

## Test Ranking After Retraining on Train + Validation

| Rank | Model | F1 | Accuracy | AP | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| 1 | Lemma + POS + Style Logistic Regression | 0.6844 | 0.6840 | 0.7354 | 0.7422 |
| 2 | Stacked Raw-Text Ensemble | 0.6781 | 0.6778 | 0.7390 | 0.7441 |
| 3 | Raw-Text Hybrid Linear SVM | 0.6708 | 0.6730 | 0.7140 | 0.7288 |
| 4 | Latent Semantic Logistic Regression | 0.6427 | 0.6449 | 0.6952 | 0.7032 |
| 5 | Word + Character Linear SVM | 0.6303 | 0.6411 | 0.7023 | 0.7018 |

## Hardest Product-Review Groups

| Group | Rows | Accuracy | F1 | False positives | False negatives |
| --- | --- | --- | --- | --- | --- |
| amazon_product_reviews | 2098 | 0.6730 | 0.6708 | 335 | 351 |

## Hardest External Categories

| Group | Rows | Accuracy | F1 | False positives | False negatives |
| --- | --- | --- | --- | --- | --- |
| clothing_shoes_and_jewelry_5 | 580 | 0.5259 | 0.3560 | 69 | 206 |
| toys_and_games_5 | 569 | 0.5378 | 0.4555 | 82 | 181 |
| pet_supplies_5 | 606 | 0.5413 | 0.5018 | 97 | 181 |
| tools_and_home_improvement_5 | 581 | 0.5473 | 0.4440 | 66 | 197 |
| sports_and_outdoors_5 | 527 | 0.5693 | 0.4709 | 68 | 159 |

## Interpretability Snapshot

- Strong deceptive indicators from the raw-text hybrid SVM: lemma_ngrams__really, lemma_ngrams__me, lemma_ngrams__http, word_ngrams__http, pos_ngrams__NNP NNP NNP
- Strong deceptive indicators from the lemma/POS/style model: lemma_ngrams__really, lemma_ngrams__quality, lemma_ngrams__http, lemma_ngrams__this, lemma_ngrams__me
- Ensemble meta-weights: word_char_linear_svm=0.096, lemma_pos_style_logreg=1.518, latent_semantic_logreg=1.302, raw_text_hybrid_svm=0.021

## Notes

- The prototype now trains on genuine raw text and derives NLP signals through tokenization, lemmatization, POS tagging, stylometric extraction, and sentiment scoring.
- Model selection uses the official DIFrauD train/validation/test split instead of the earlier Ott fold package.
- External transfer to the supplemental Hugging Face dataset is useful as a stress test, but it should be interpreted conservatively because the secondary labels mix computer-generated and original reviews.
