<a name="top"></a>
<div align="center">
<img src="./assets/fa-hero.svg" alt="FoodieAI — Smart Nutrition Engine" width="100%"><img src="./assets/fa-highlights.svg" alt="FoodieAI Metrics — 34 Food Classes, 160x160 RGB, 2 AI Models, 3 Sentiments" width="100%"><img src="./assets/fa-pipeline.svg" alt="Dual-Stream AI Architecture — ResNet-50 & Bi-LSTM" width="100%"><img src="./assets/fa-models.svg" alt="Model Specifications" width="100%"><img src="./assets/fa-footer.svg" alt="FoodieAI Footer" width="100%">
</div>

<br/>

<details>
<summary><sub><b>✦ &nbsp; G E T T I N G &nbsp; S T A R T E D &nbsp; ( G I T &nbsp; L F S &nbsp; &amp; &nbsp; S T R E A M L I T )</b></sub></summary>
<br/>

### 1. Clone the repository (includes Git LFS models)
```bash
git clone https://github.com/Rawda-Hafez/FoodieAI-Smart-Nutrition.git
cd FoodieAI-Smart-Nutrition
git lfs install
git lfs pull
```

### 2. Install dependencies &amp; run
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Open **`http://localhost:8501`** in your browser.

</details>

<details>
<summary><sub><b>✦ &nbsp; 3 4 &nbsp; S U P P O R T E D &nbsp; F O O D &nbsp; C A T E G O R I E S</b></sub></summary>
<br/>

`apple_pie` · `Baked Potato` · `burger` · `butter_naan` · `chai` · `chapati` · `cheesecake` ·
`chicken_curry` · `chole_bhature` · `Crispy Chicken` · `dal_makhani` · `dhokla` · `Donut` ·
`fried_rice` · `Fries` · `Hot Dog` · `ice_cream` · `idli` · `jalebi` · `kaathi_rolls` ·
`kadai_paneer` · `kulfi` · `masala_dosa` · `momos` · `omelette` · `paani_puri` · `pakode` ·
`pav_bhaji` · `pizza` · `samosa` · `Sandwich` · `sushi` · `Taco` · `Taquito`

</details>

<details>
<summary><sub><b>✦ &nbsp; P R O J E C T &nbsp; S T R U C T U R E &nbsp; &amp; &nbsp; R E Q U I R E M E N T S</b></sub></summary>
<br/>

```text
FoodieAI-Smart-Nutrition/
├── app/
│   └── app.py              # Streamlit web application
├── models/
│   ├── final_food_model.h5 # ResNet-50 food classifier  (Git LFS)
│   ├── sentiment_lstm.h5   # Bi-LSTM sentiment model    (Git LFS)
│   └── tokenizer.pkl       # Text tokenizer             (Git LFS)
├── notebook/
│   ├── CV.ipynb            # Computer Vision training notebook
│   └── NLP (1).ipynb       # NLP training notebook
├── assets/                 # README showcase SVGs
├── requirements.txt        # Python 3.10+, TensorFlow 2.15+, Streamlit 1.35+
└── README.md
```

</details>

<br/>

<div align="center">
  <a href="#top"><sub>↑ Back to Top</sub></a>
</div>
