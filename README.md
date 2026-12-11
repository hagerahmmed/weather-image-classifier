# Weather Image Classifier (Deep Learning course project)

Classifies a photo into 5 weather classes: **cloudy, foggy, rainy, shine (sunny), sunrise**.

## Results (held-out test set, 213 images)
| Model | Val acc | Test acc | Macro-F1 |
|---|---|---|---|
| Baseline CNN (from scratch, ~0.31M params) | 90.6% | 92.5% | 0.923 |
| MobileNetV2, frozen (head only) | 91.6% | 90.6% | 0.901 |
| **MobileNetV2, fine-tuned** | 93.9% | **95.3%** | **0.952** |

95% Wilson CI for the fine-tuned test accuracy: 91.6% - 97.4% (203/213 correct).

## Run the demo
```
pip install -r requirements.txt
python app.py
```

## Data
Multi-class Weather Dataset + foggy images, from the GitHub repo `ShivangModi/WeatherClassIdentification` (folder `dataset/`, 1500 images).
Not included here (141 MB). `src/prep.py` removes corrupt/duplicate images (80 removed -> 1420), `src/split.py` makes the stratified 70/15/15 split (seed 42).

## Reproduce
Run in `src/` order: `prep.py`, `split.py`, `baseline.py`, `tl_stage1.py`, `tl_stage2.py`, `evaluate.py`, `gradcam.py`
(the training scripts are resumable chunk by chunk via `EP=<epochs>`; on a GPU just set a large EP).
Pretrained weights: Keras MobileNetV2 ImageNet `no_top` h5 (`mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5`) placed in `weights/mnv2.h5`.
