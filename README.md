# 🍽️ FoodieAI — Smart Nutrition Engine

> An AI-powered food recognition and smart nutrition tracking web application built with TensorFlow & Streamlit.

---

## ✨ Features

- 🔬 **Food Classification** — Identifies **34 food categories** using a fine-tuned **ResNet-50** model
- 📝 **Sentiment Analysis** — Analyzes meal reviews using a **Bi-LSTM** NLP model
- 📊 **Nutrition Tracking** — Calorie, protein, and carb breakdown per meal
- 📜 **Daily Log** — Track your meals and monitor total calorie intake per session

---

## 🗂️ Project Structure

```
project_2/
├── app/
│   └── app.py              # Streamlit web application
├── models/
│   ├── final_food_model.h5 # ResNet-50 food classifier  (Git LFS)
│   ├── sentiment_lstm.h5   # LSTM sentiment model        (Git LFS)
│   └── tokenizer.pkl       # Text tokenizer              (Git LFS)
├── notebook/
│   ├── CV.ipynb            # Computer Vision training notebook
│   └── NLP (1).ipynb       # NLP training notebook
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository (includes large model files via Git LFS)

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

> ⚠️ **Git LFS required** — The model files are stored with Git LFS.
> Install it from [git-lfs.com](https://git-lfs.github.com/) then run:
> ```bash
> git lfs install
> git lfs pull
> ```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app/app.py
```

Then open your browser at **http://localhost:8501** 🎉

---

## 🧠 Models

| Model | Architecture | Task | Input | Output |
|---|---|---|---|---|
| Food Classifier | ResNet-50 (Transfer Learning) | Image Classification | 160×160 RGB | 34 food classes |
| Sentiment Model | LSTM | Text Sentiment | Review text | Positive / Neutral / Negative |

---

## 🍔 Supported Food Categories

`apple_pie` · `Baked Potato` · `burger` · `butter_naan` · `chai` · `chapati` · `cheesecake` ·
`chicken_curry` · `chole_bhature` · `Crispy Chicken` · `dal_makhani` · `dhokla` · `Donut` ·
`fried_rice` · `Fries` · `Hot Dog` · `ice_cream` · `idli` · `jalebi` · `kaathi_rolls` ·
`kadai_paneer` · `kulfi` · `masala_dosa` · `momos` · `omelette` · `paani_puri` · `pakode` ·
`pav_bhaji` · `pizza` · `samosa` · `Sandwich` · `sushi` · `Taco` · `Taquito`

---

## 📦 Requirements

- Python 3.10+
- TensorFlow 2.15+
- Streamlit 1.35+

See [`requirements.txt`](requirements.txt) for the full list.

---

*Neural Networks Course — 2026*
