# Skin lesion classification — Kaggle IMA205 (2022)

> Classifying dermoscopic images of skin lesions into 8 diagnostic categories. Course challenge at Télécom Paris (IMA205), run on [Kaggle](https://www.kaggle.com/competitions/ima205-challenge-2022/leaderboard).

## Approach

1. **Data analysis**: the classes are strongly imbalanced, so per-class weights are computed and reused both in the loss and in the metric.
2. **Dataset pipeline**: a PyTorch `Dataset` that loads the challenge images with data augmentation.
3. **Model**: transfer learning by fine-tuning ImageNet-pretrained CNNs (ResNet-101, EfficientNet).

## Result

**Weighted accuracy of 0.80** on the challenge leaderboard (accuracy weighted by class to compensate for the imbalance).

## Files

| File | Content |
|---|---|
| `Analyse de donnees.ipynb` | Data exploration, class imbalance, class weights and class ↔ id mapping |
| `dataset.py` | Dataset class for the challenge data |
| `Kaggle IMA205.ipynb` | Training and evaluation |
| `classes_weights.json`, `id_to_class.json` | Weights and mapping produced by the analysis |

**Stack**: Python · PyTorch · torchvision · Jupyter
