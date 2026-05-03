# 🛡️ Phishing URL Detector

A **professional full-stack ML web app** that detects phishing URLs using
Random Forest and 60+ automatically extracted features.

---

## 📁 Project Structure

```
phishing_detector/
├── app.py                 ← Streamlit dashboard (run this)
├── main.py                ← Training script
├── feature_extractor.py   ← URL → 60+ features
├── requirements.txt       ← Python dependencies
├── model.pkl              ← Trained model (auto-generated)
├── features.pkl           ← Feature names (auto-generated)
├── metrics.json           ← Accuracy / AUC / CM (auto-generated)
├── history.csv            ← Prediction log (auto-generated)
└── dataset.csv            ← Training data (auto-generated or yours)
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python main.py
```
This generates `model.pkl`, `features.pkl`, and `metrics.json`.

### 3. Launch the dashboard
```bash
streamlit run app.py
```

Open your browser → `http://localhost:8501`

---

## 🧠 How it works

```
User enters URL
      ↓
feature_extractor.py  (60+ features extracted automatically)
      ↓
StandardScaler  →  RandomForestClassifier
      ↓
Prediction: Phishing / Legitimate  +  Confidence %
```

### Features extracted (60+)
| Category | Examples |
|---|---|
| **Length-based** | url_length, hostname_length, path_length |
| **Count-based** | num_dots, num_hyphens, num_slashes, num_digits |
| **Entropy** | url_entropy, hostname_entropy, path_entropy |
| **Structural flags** | has_ip, is_https, has_at, has_port, is_shortened |
| **Subdomain** | subdomain_count, subdomain_length, subdomain_entropy |
| **Suspicious content** | suspicious_word_count, has_login, brand_in_path |
| **Obfuscation** | num_encoded_chars, has_hex, num_special_chars |
| **TLD** | tld_length, rare_tld, tld_parts |
| **WHOIS / DNS** | domain_age_days, resolves |

---

## 📊 Dashboard Features

| Tab | Contents |
|---|---|
| **🔍 Detect URL** | URL input → verdict + confidence + feature table + SHAP chart |
| **📊 Model Charts** | Confusion matrix, ROC curve, feature importances |
| **🕑 History** | All past predictions with download button |

---

## 🗂️ Using Your Own Dataset

If you have a labelled URL dataset, place it at `dataset.csv` with columns:

```
url,label
https://google.com,0
http://paypa1-login.tk/verify,1
```

Then re-run `python main.py`.

---

## ⚙️ Model Configuration

Edit the classifier in `main.py`:

```python
RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `scikit-learn` | RandomForestClassifier + Pipeline |
| `streamlit` | Web dashboard |
| `tldextract` | Domain/TLD parsing |
| `python-whois` | Domain age lookup |
| `matplotlib` / `seaborn` | Charts |
| `pandas` / `numpy` | Data handling |
