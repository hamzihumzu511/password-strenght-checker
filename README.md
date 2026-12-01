# Password Strength Checker (Machine Learning + Flask)

Labels are rebuilt from length + uppercase/lowercase/number/special (see `rule_label` in features.py).

Predicts whether a password is **Weak / Medium / Strong** using a Decision Tree trained on ~669,000 passwords.

## Project structure
```
features.py        feature extraction (length, uppercase, lowercase, numeric, special)
train.py           cleaning + training + evaluation, saves model/password_model.joblib
test_model.py      loads the saved model and tests sample passwords
app.py             Flask backend (/ and /api/predict)
templates/         index.html (frontend page)
static/            style.css, app.js
data/data.csv      dataset (password, strength 0/1/2)
```

## How to run
```bash
pip install -r requirements.txt
python train.py        # trains and saves the model
python test_model.py   # tests it
python app.py          # open http://127.0.0.1:5000
```

## API
`POST /api/predict` with `{"password": "abc123"}` returns strength, confidence, probabilities and extracted features.
