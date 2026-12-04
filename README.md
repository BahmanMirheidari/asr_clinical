# ASR Clinical Text Classifier/Regressor

Small, speaker-safe training template for ASR transcripts from Q1-Q13/Q14 tasks.

## Inputs

ASR text file:

```text
UTT_ID;TEXT
X_123_2025_01_01_07_24_Q1;the transcribed response...
X_123_2025_01_01_07_24_Q2;another response...
```

Demographics CSV:

```text
speaker_id,class1,score1,score2
X_123,MCI,12,4.5
X_124,HC,,2.1
```

`speaker_id` must match the first two underscore-separated parts of `UTT_ID`, for example `X_123`.

## Classification

```bash
python -m asr_clinical.train \
  --asr-file data/asr.txt \
  --demo-file data/demographic_info.csv \
  --target-column class1 \
  --task classification \
  --model-name distilroberta-base \
  --output-dir outputs/class1
```

## Regression

Rows with missing scores are ignored automatically.

```bash
python -m asr_clinical.train \
  --asr-file data/asr.txt \
  --demo-file data/demographic_info.csv \
  --target-column score1 \
  --task regression \
  --model-name distilroberta-base \
  --output-dir outputs/score1
```

## Useful Options

```bash
--aggregate-level speaker      # question/session/speaker metrics
--text-mode question           # question rows
--text-mode session_concat     # concatenate Q1-Q14 per session
--num-folds 5
--test-size 0.1
--loss focal                   # classification only: ce or focal
--class-weights balanced       # classification only: none or balanced
--splits-folder splits         # use existing foldN_train/val/test speaker CSVs
--filter-questions Q1 Q2 Q8    # keep only selected questions
--question-importance
```

The train/test split and CV folds are grouped by speaker to avoid speaker leakage.

## Shared Modality Experiments

`--splits-dir` is a shared speaker-split cache. The first run in an empty
directory writes `foldN_train.csv`/`foldN_val.csv` directly in it, alongside
`final_train.csv`, `final_val.csv`, and `final_test.csv`. The outer folds cover
all non-test speakers (train plus validation); with `--test-frac 0`, that is the
entire eligible dataset. Older caches with folds in `cv_non_test/` are also
reused. Audio-only, text-only, and fusion runs must pass the same explicit
`--splits-dir` and use the same ASR/demo cohort to guarantee identical speaker
assignments. Later runs reuse those exact assignments; the seed and split
fractions apply only when the cache is first created. The requested fold count
must still match. If a populated directory does not match the current speaker
roster or fold count, the program stops instead of silently making new folds.
Keep `--questions` out of the split definition: all valid ASR questions
establish the shared cohort, while selected questions control only text
modeling. A directory containing direct `foldN_train.csv`/`foldN_val.csv`
files can be imported if they form a complete speaker-level K-fold: train and
validation are disjoint, each fold covers the same CV cohort, and each speaker
is validation exactly once. Speakers outside that cohort are preserved as the
final test set. The same directory can be passed to `feature_selection.py`,
which fits feature ranking and voting on each fold's training speakers only.

Set a nonzero `--test-frac` to reserve a final held-out test set. Audio-only and
text-only report that final-test result; the current fusion stage reports its
outer-fold CV metrics and does not score the reserved final test. OOF output
aggregation now verifies that each expected non-test speaker appears in exactly
one validation fold; stale or incomplete modality caches are recomputed instead
of being silently copied. Regression meta-models standardize input features
inside each training fold, and the scaler is saved with the model. Target
normalization is also fold-local; RMSE and MAE remain reported in the original
score units. The examples
below reserve 10%; set `--test-frac 0` only when you intentionally want no final
holdout. Use a separate output directory for each model/configuration, but the
same `--splits-dir`.

### Fold-local feature selection

Either `question_ensemble_fusion.py` or `feature_selection.py` can initialize
an empty shared split directory. Both write the same speaker assignments and
final split files. Feature selection now requires the same `--asr-file` and
`--demo` inputs as QEF, and uses QEF's ASR parsing, target filtering, and
speaker-level split algorithm. Split CSVs contain the complete current
ASR/demo-merged utterance rows (including utterance/question/text/label), not
ID-only lists. Existing ID-only caches are hydrated in place while preserving
their speaker assignments. A populated cache is reused and rejected if the
ASR/demo cohort or fold count is incompatible. Use the same task, target, seed,
fold count, split fractions, ASR file, and demo file in both commands. The
printed cohort counts distinguish speakers held out for final test from
feature participants excluded because they are not in the eligible ASR/demo
cohort. Each fold writes its own selected train and validation feature tables;
those fold-local rankings are used only to form the cross-fold consensus, not
for test/evaluation. After CV, features are ordered by selection frequency and
then mean rank. `selected_features.csv` contains the final feature names and
agreement statistics. `selected_feature_data.csv` contains one row per matched
speaker, with the speaker ID, target, and selected feature columns. Feature
missing values are preserved; fit any imputer inside the downstream training
folds. `--final-top-k` controls the consensus list size and defaults to
`--top-k`.

```bash
python -m asr_clinical.feature_selection \\
  --input data/audio_features.csv \\
  --asr-file data/asr.txt \\
  --demo data/demographic_info.csv \\
  --target-col class1 --task classification \\
  --id speaker_id \\
  --splits-dir outputs/shared_class1_splits \\
  --train-frac 0.8 --val-frac 0.1 --test-frac 0.1 \\
  --n-cv-folds 5 --seed 42 \\
  --top-k 40 --final-top-k 40 --output outputs/feature_selection
```

The final outputs are `selected_features.csv` and `selected_feature_data.csv`.
Per-fold ranking and agreement reports remain under `foldN/` for auditing.

Classification results include ROC-AUC (macro one-vs-rest for multiclass) when
class probabilities are available. OOF and held-out predictions also get a
speaker-clustered percentile bootstrap report with 95% CIs and 1,000 repeats,
for example `text_only/text_only-confidence.csv`,
`audio_only/audio_only-confidence.csv`, or
`fusion_results/leakage_safe_5fold/early-confidence.csv`. Each CSV has rows for
`All`, `Dys`, and `Typ` and columns for the estimate, CI bounds, speaker count,
and valid bootstrap repeats. Pass `--subgroup-file dys_ids.txt` with one Dys
`speaker_id` per line; all other prediction speakers are treated as Typ. Without
that file, only the `All` rows are calculated. Adjust the defaults with
`--confidence-bootstrap-repeats` and `--confidence-level` if needed.

### Audio-only sweep

Acoustic features are the only model inputs. ASR is read only to establish the
same labeled cohort and folds as the text/fusion runs. `--audio-top-k` selects
acoustic features inside each training fold; the default keeps all features.
The stage skips language-model training, HPO, and fusion, supports the configured
ensemble, and writes OOF predictions/metrics plus a final-test prediction when
the test split is nonempty. It also saves OOF SHAP rankings in
`audio_only/shap_feature_importance.csv` and the top N in
`audio_only/shap_top_features.csv`.

```bash
COMMON=(
  --asr-file data/asr.txt
  --demo-file data/demographic_info.csv
  --target-column class1
  --task classification
  --splits-dir outputs/shared_class1_splits
  --train-frac 0.8 --val-frac 0.1 --test-frac 0.1
  --n-cv-folds 5
  --use-ensemble
  --ensemble-models linear random_forest hist_gradient_boosting svm knn
  --ensemble-weights 1.0 1.0 0.5 0.5 0.5
)

python -m asr_clinical.question_ensemble_fusion \
  --stage audio-only "${COMMON[@]}" \
  --audio-features-file data/audio_features_set1.csv \
  --audio-top-k 40 --shap-top-n 10 \
  --output-dir outputs/audio_set1_k40

python -m asr_clinical.question_ensemble_fusion \
  --stage audio-only "${COMMON[@]}" \
  --audio-features-file data/audio_features_set2.csv \
  --audio-top-k 80 --shap-top-n 10 \
  --output-dir outputs/audio_set2_k80
```

### Text-only sweep

`--questions` sets the candidate questions and `--top-k` optionally ranks/selects
the best K questions using training-fold-only question models. The text meta-model
can also be an ensemble. `--run-llm-feature-selection` with
`--feature-selection-top-n` selects embedding dimensions inside each training
fold; do not combine it with a non-`none` `--embedding-reduction` setting.

```bash
python -m asr_clinical.question_ensemble_fusion \
  --stage text-only "${COMMON[@]}" \
  --model-name distilroberta-base \
  --questions Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q9 Q10 Q11 Q12 Q13 \
  --top-k 5 \
  --run-llm-feature-selection --feature-selection-top-n 40 \
  --embedding-layer -1 --embedding-pooling mean \
  --epochs 5 --output-dir outputs/text_qtop5_emb40

python -m asr_clinical.question_ensemble_fusion \
  --stage text-only "${COMMON[@]}" \
  --model-name distilroberta-base \
  --questions Q1 Q2 Q8 Q10 Q13 --top-k 3 \
  --embedding-reduction none --epochs 5 \
  --output-dir outputs/text_q1_q2_q8_q10_q13_top3
```

The text-only stage skips HPO and fusion. Results are saved under
`<output-dir>/text_only/`, including per-fold predictions, aggregate metrics,
question-selection scores, embeddings, and the final meta-model.

### Fuse The Chosen Runs

Choose the best text and audio runs by their speaker-level CV metrics. Copy their
prediction folders into a new fusion output directory, then run `--stage fusion`
with the same split cache and cohort. The fusion stage finds those saved
predictions and uses them as the text-only/audio-only baselines while computing
the requested fusion methods. Fusion can still run its HPO/embedding steps when
their caches are absent; the audio-only and text-only stages themselves do not
run HPO.

```bash
BEST_TEXT=outputs/text_qtop5_emb40
BEST_AUDIO=outputs/audio_set1_k40
FUSION_OUT=outputs/best_fusion
mkdir -p "$FUSION_OUT/text_only" "$FUSION_OUT/audio_only"
cp -R "$BEST_TEXT/text_only/." "$FUSION_OUT/text_only/"
cp -R "$BEST_AUDIO/audio_only/." "$FUSION_OUT/audio_only/"

python -m asr_clinical.question_ensemble_fusion \
  --stage fusion \
  --asr-file data/asr.txt \
  --demo-file data/demographic_info.csv \
  --target-column class1 --task classification \
  --model-name distilroberta-base \
  --audio-features-file data/audio_features_set1.csv \
  --questions Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q9 Q10 Q11 Q12 Q13 \
  --top-k 5 --audio-top-k 40 --splits-dir outputs/shared_class1_splits \
  --train-frac 0.8 --val-frac 0.1 --test-frac 0.1 --n-cv-folds 5 \
  --use-ensemble \
  --ensemble-models linear random_forest hist_gradient_boosting svm knn \
  --ensemble-weights 1.0 1.0 0.5 0.5 0.5 \
  --run-llm-feature-selection --feature-selection-top-n 40 \
  --fusion-methods all --fusion-novel all \
  --embedding-reduction none --output-dir "$FUSION_OUT"
```

The selected text/audio output directories must come from runs with the same
target, shared splits, and fold count. For text question selection, pass the same
`--questions` and `--top-k` to fusion. Audio SHAP describes acoustic input
features; question-specific LLM embedding dimensions are high-dimensional and
not a useful substitute for question-level importance.

## Existing Split Files For `train.py`

This is the separate `asr_clinical.train` CLI. The shared split-cache workflow
for `question_ensemble_fusion` is described above.

If you already generated speaker-safe splits, place files like this in one folder:

```text
splits/fold0_train.csv
splits/fold0_val.csv
splits/fold0_test.csv
splits/fold1_train.csv
splits/fold1_val.csv
splits/fold1_test.csv
```

Each split file must contain a `speaker_id` column. Other columns such as `class1`
can be present and are ignored for splitting.

```bash
python -m asr_clinical.train \
  --asr-file data/asr.txt \
  --demo-file data/demographic_info.csv \
  --target-column class1 \
  --task classification \
  --splits-folder splits \
  --output-dir outputs/class1_external_splits
```

For each fold, the model trains on `foldN_train.csv`, early-stops on
`foldN_val.csv`, and evaluates on `foldN_test.csv` if it exists. If no test file
exists for a fold, validation predictions are used as that fold's CV prediction.

After fold evaluation, a final model is also trained the same way as the default
workflow: the full usable dataset is split into a fresh speaker-safe final holdout
using `--test-size`, then `final_model` is trained on the remaining trainval data
and evaluated on that held-out final test set.

If a fold already has a saved `model/`, training for that fold is skipped. Missing
prediction or metric files are regenerated from the saved model. Existing
`final_model/model` is handled the same way.

## SHAP Question Importance

After training with question-level inputs, run SHAP over the saved prediction table:

```bash
python -m asr_clinical.shap_questions \
  --predictions-file outputs/class1/cv_predictions.csv \
  --task classification \
  --group-level speaker \
  --output-file outputs/class1/shap_question_importance.csv
```

This explains which questions contribute most to a small meta-model trained on the
per-question probabilities. The built-in `--question-importance` option in training
also writes ablation importance, which is often the cleaner sanity check.

## Inference

Create a JSON file with one dictionary per person/session:

```json
[
  {
    "Q1": "the participant answer to question one",
    "Q2": "the participant answer to question two"
  },
  {
    "Q1": "another participant answer",
    "Q3": "missing questions are fine"
  }
]
```

Run classification inference:

```bash
python -m asr_clinical.inference \
  --model-path outputs/class1 \
  --input-json data/new_answers.json \
  --output-json outputs/class1/new_predictions.json
```

You can also call it from Python:

```python
from asr_clinical.inference import predict_answers

results = predict_answers(
    answers=[{"Q1": "text", "Q2": "more text"}],
    model_path="outputs/class1",
)
```

## Per-Question Embedding Ensemble

Train one fine-tuned model per question, save embeddings, rank question embeddings,
and train a final speaker-level meta-model:

```bash
python -m asr_clinical.question_ensemble \
  --asr-file data/asr.txt \
  --demo-file data/demographic_info.csv \
  --target-column class1 \
  --task classification \
  --model-name distilroberta-base \
  --questions Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q9 Q10 Q11 Q12 Q13 \
  --top-k 5 \
  --output-dir outputs/question_ensemble_class1
```

For regression, change `--task regression` and use a score column. The output
folder contains `question_models/Q*/model`, per-question embedding CSVs,
`question_embedding_importance.csv`, `selected_questions.csv`,
`meta_model.joblib`, and final meta-test predictions/metrics.

The script evaluates every top-k question subset from `k=1` to all available
questions using the question-importance ranking. Results are saved to:

```text
topk_meta_metrics.csv
topk_meta_metrics.json
topk_meta_models/top_1_predictions.csv
topk_meta_models/top_1_metrics.json
topk_meta_models/top_2_predictions.csv
...
best_topk_summary.json
```

For classification, `topk_meta_metrics.csv` includes `macro_f1`, `weighted_f1`,
`balanced_accuracy`, and a `matches_or_beats_all_questions` column. For
regression, it includes `mae`, `rmse`, and `r2`. The best top-k model is also
copied to `meta_model.joblib`, `meta_test_predictions.csv`, and
`meta_test_metrics.json`.
