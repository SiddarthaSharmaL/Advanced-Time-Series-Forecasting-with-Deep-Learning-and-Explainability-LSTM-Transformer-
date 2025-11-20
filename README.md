---

 ## **Advanced Time Series Forecasting with Deep Learning & Explainability**

This project demonstrates multivariate time-series forecasting using **LSTM** and **Transformer-based models** (Seq2Seq, Informer, Autoformer, TFT). It integrates **explainability (XAI)** tools such as SHAP, attention visualization, and Integrated Gradients to provide transparent, interpretable deep-learning forecasts.

---

## **Features**

* LSTM, GRU, Seq2Seq, Transformer, TFT
* Multi-step & multi-horizon forecasting
* SHAP, attention maps, IG explainability
* Sliding windows, feature engineering, normalization
* Uncertainty estimation (quantile loss / MC dropout)

---

## **Project Structure**

```
models/        # LSTM + Transformer architectures
utils/         # Preprocessing helpers
explainability/# SHAP, attention, IG scripts
notebooks/     # Training & evaluation
data/          # Dataset folder
```

---

## **Setup**

```bash
pip install -r requirements.txt
```

---

## **Train**

```bash
python train.py --model lstm
python train.py --model transformer
```

---
 **Explainability**

```bash
python explainability/shap_analysis.py
python explainability/attention_visualize.py
```

---


