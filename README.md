# TEBOL — Text-Based Embedding for Object Localization

A novel method for interpretable image classification that explains predictions
through semantic concepts rather than visual saliency.
Five binary pairs: acousticguitar/violin, ambulance/firetruck, ant/bee,
cucumber/zucchini, hotpot/vase.

The whole pipeline on one photograph, end to end, is in
[`notebooks/tebol_pipeline.ipynb`](notebooks/tebol_pipeline.ipynb).

![The four phases of the pipeline](docs/pipeline.png)

## Pipeline

| phase | step | script |
|---|---|---|
| **A — Captioning** | A vision model describes each photograph, 8 lengths × 5 repetitions. | `01_caption.py` |
| **B — Embedding** | Every distinct word is embedded once; a caption is the mean of its word vectors. | `02_embed.py` |
| **C — Concept discovery** | Logistic regression classifies that mean, 5-fold CV × 5 repeats. | `03_train_smer.py` |
| | SMER scores each word by its contribution, and ranks them. | `03_train_smer.py` |
| | LIME explains the same captions, as the comparison. | `09_lime.py` |
| | AOPC tests both rankings by deleting their top words. | `07_aopc.py` |
| **D — Localization** | The top-ranked words go back to the vision model, which returns a box for them. | `23_bbox.py` |

## Data

| what | where | note |
|---|---|---|
| photographs, bounding-box annotations | [ImageNet](https://www.image-net.org) (Deng et al., 2009) | not redistributed: `data/raw/` and `data/annotations/` are git-ignored |
| tags | ImageNet-Captions (Fang et al., 2022) | per-class lists in `data/manifest/tags/` |
| class names, synonyms | `data/manifest/synset_words.csv`, `data/manifest/class_terms.csv` | |
| which 14,351 images | the `stem` field of every row of `artifacts/captions/<pair>/*.jsonl.gz` | ImageNet synset and image identifier |
| Qwen3-VL descriptions | `artifacts/captions/` | gzip, one row per image, length and repetition |
| GPT-4o configuration | `artifacts/embeddings/openai__text-embedding-ada-002/` | the word indices (`index/`), vocabulary (`vocab.csv`) and the ada-002 vectors (`vocab.npz`, 33 MB) of the original run's descriptions; `scripts/reproduce_gpt4o.py` refits the classifier on them offline, with no API call, and reproduces the GPT-4o accuracies of the paper to 1e-15 (`results/metrics/gpt4o_reproduction.csv`). The descriptions themselves are not stored as text: the original run is in the `Diplom` folder outside this repository; scripts that read it take its `data` folder from the `TEBOL_DIPLOM_DATA` environment variable. For cucumber / zucchini 698 words were embedded again through the API by `scripts/embed_tokens_ada.py`, because the original vectors of that pair came from an earlier embedding model; `scripts/build_gpt4o_inputs.py` rebuilds the folder from the original run and is not runnable without it |
| user study | `data/survey/ratings.csv`, `results/metrics/survey_stats.csv`, `survey_counts.csv` | `ratings.csv` holds the 270 participants' answers without any identifier, date, group or text (`data/survey/README.md` lists the columns); `scripts/survey_stats.py` computes every number of the user study from it and from the coded comments (`data/manifest/survey_comment_codes.csv`, codes only). `scripts/survey_anonymize.py` makes `ratings.csv` from the LimeSurvey export, which holds the individual comments and is not part of the repository |
| word vectors, explanations, results | `artifacts/`, `results/` | what the scripts above write. Committed: result tables and figures, per-word SMER rankings, bounding-box replies, VGG16 and other baseline predictions. Not committed because of size: word vectors (`vocab.npz`) and per-description explanations, which `02_embed.py` and `03_train_smer.py` regenerate |

The worked-example table of the paper (one caption, word by word, with the SMER and LIME scores) is `results/reports/06_smer_example_paper.md`, written by `python scripts/06_worked_examples.py --setup 5 --stem n02206856_1815 --rep 3 --out results/reports/06_smer_example_paper.md` after `03_train_smer.py` and `09_lime.py` have produced the per-description explanations.

`scripts/qualitative_figures.py` draws the LIME and Grad-CAM figures of the paper and `scripts/lime_figure_checks.py`
tests them; `scripts/survey_gradcam.py` computes the survey's Grad-CAM heatmaps for the predicted and the named class.

## Evaluation baselines

Each baseline answers the same question as the pipeline, with one step of it
taken away, so the accuracy it loses is what that step contributes. All are
scored on the same images, the same 5 × 5 folds and the same image-level rule (for the GPT-4o
configuration, 14,349 of the 14,351 images have a description from the original run. The other two,
`n07718472_4521` and `n07590611_10775`, were described later, on 2026-11-18 with `gpt-4o-2024-08-06`,
by `scripts/describe_missing_gpt4o.py`; their text, model snapshot and timestamps are in
`data/gpt4o_added/descriptions.csv`, and `scripts/build_gpt4o_inputs.py --added` adds them.
The GPT-4o rows cover all 14,351 images).

| baseline | what it does | phase compared |
|---|---|---|
| **LR no-class** | the same classifier on captions with the class word deleted | A — what the description carries once the label is gone |
| **name in text** | string matching: looks for either class name in the caption text, no model | C — is the classifier doing more than reading the label |
| **zero-shot** | asks the same vision model to classify the image directly | A–C — did captioning and training beat asking it outright |
| **CLIP / CoCa** | picks the nearer of two class prompts by cosine similarity | A–C — can a small untrained model do it without captions |
| **CLIP / CoCa probe** | the same classifier on frozen image vectors, the encoder never shown a class name | A–B — is a caption a better representation than the image |

Accuracy at 5-word captions, image level, ± is the 95% half-width:

| pair | LR caption | LR no-class | name in text | zero-shot | CLIP | CLIP probe | CoCa | CoCa probe |
|---|---|---|---|---|---|---|---|---|
| acousticguitar/violin | **0.9907** ±.001 | 0.8177 ±.006 | 0.8440 ±.012 | 0.9848 ±.004 | 0.9737 ±.005 | 0.9822 ±.002 | 0.9788 ±.005 | 0.9830 ±.002 |
| ambulance/firetruck | 0.9852 ±.002 | 0.8794 ±.007 | 0.9225 ±.010 | 0.9853 ±.004 | 0.9822 ±.005 | **0.9861** ±.002 | 0.9787 ±.005 | 0.9788 ±.002 |
| ant/bee | **0.9849** ±.002 | 0.8868 ±.005 | 0.8975 ±.010 | 0.9772 ±.005 | 0.9426 ±.008 | 0.9689 ±.003 | 0.9384 ±.008 | 0.9606 ±.003 |
| cucumber/zucchini | **0.9410** ±.004 | 0.7087 ±.010 | 0.8191 ±.015 | 0.8882 ±.013 | 0.6709 ±.019 | 0.8242 ±.005 | 0.7150 ±.018 | 0.8240 ±.005 |
| hotpot/vase | 0.9976 ±.001 | 0.9967 ±.001 | 0.6460 ±.019 | 0.9980 ±.002 | 0.9951 ±.003 | **0.9992** ±.001 | 0.9980 ±.002 | 0.9988 ±.001 |

Intervals are not the same kind and should not be compared as widths: a
t-interval over 25 folds where a model is refit, a bootstrap over images where
it is not. Paired differences and significance are in
[`results/metrics/baselines_w05.csv`](results/metrics/baselines_w05.csv).

```
python scripts/24_baselines.py run --pair ant_bee --baseline clip
python scripts/24_baselines.py table
```

## More than two classes

The decomposition does not depend on there being two classes: it needs mean
pooling and the logit to be linear, and both hold for any number. Run on
cucumber, zucchini and hotpot, one-vs-rest so each class gets its own weight
vector and each word one score per class, it rebuilds every logit to 8e-06 —
float32 rounding (largest gap over every held-out description, `results/metrics/decomposition_gap.csv`). Image-level accuracy 0.9500 ±.003, and hotpot is 99.6%
correct while the two vegetables take 6.0% and 5.5% of each other.

Worked example: [`notebooks/tebol_multiclass.ipynb`](notebooks/tebol_multiclass.ipynb).

```
python scripts/25_multiclass.py
```

The script reads the word vectors (`vocab.npz`), which are not committed, so on a fresh clone run `scripts/02_embed.py` first.
