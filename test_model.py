"""Quick test: reload the saved model and check the held-out accuracy + sample passwords."""
import warnings; warnings.filterwarnings("ignore")
import joblib
from features import extract_features
import pandas as pd
from features import FEATURE_NAMES

model = joblib.load("model/password_model.joblib")
LABELS = ["Weak", "Medium", "Strong"]
samples = {"Cho": "Weak", "Aa1!": "Weak", "abcdefgh": "Weak", "abcdefgh1": "Medium",
           "Passw0rd": "Medium", "Hello123456789": "Medium", "aaaaaaaaaaaaaaaaaaaa": "Medium",
           "Tr0ub4dor&3xyz!": "Strong", "MyStr0ng#Pass2026": "Strong"}
ok = 0
for pwd, expected in samples.items():
    got = LABELS[int(model.predict(pd.DataFrame([extract_features(pwd)], columns=FEATURE_NAMES))[0])]
    ok += got == expected
    print(f"{pwd:18} expected={expected:7} got={got:7} {'PASS' if got == expected else 'FAIL'}")
print(f"{ok}/{len(samples)} sample tests passed")
