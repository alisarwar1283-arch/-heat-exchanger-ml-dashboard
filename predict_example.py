import joblib, pandas as pd
m = joblib.load("best_model.joblib")            # Polynomial Regression (deg 2)
Th, mc, mh = 200.0, 2.5, 1.0                    # Th_in (°C), mc_in (kg/s), mh (kg/s)
Tref, Tmid = 25.0, 200.0
sat = 1 - __import__("math").exp(-mc / mh)
X = pd.DataFrame([{"Th_in_C": Th, "Th_sq": (Th - Tmid) ** 2, "Th_x_sat": (Th - Tref) * sat}])[m["features"]]
print("Predicted heat duty (kW):", m["model"].predict(X)[0])
