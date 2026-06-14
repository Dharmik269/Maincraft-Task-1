"""
House Price Predictor — Simple CLI Tool
Usage: python predict_ui.py
"""
import pickle, sys
import pandas as pd

FEATURES = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
            'Population', 'AveOccup', 'Latitude', 'Longitude']

DEFAULTS = {'MedInc': 5.0, 'HouseAge': 20, 'AveRooms': 5.0,
            'AveBedrms': 1.1, 'Population': 1000, 'AveOccup': 3.0,
            'Latitude': 37.8, 'Longitude': -122.3}

DESCRIPTIONS = {
    'MedInc'    : 'Median income of households (e.g. 5.0 = $50k/year)',
    'HouseAge'  : 'Median house age in years (e.g. 20)',
    'AveRooms'  : 'Average rooms per house (e.g. 5.0)',
    'AveBedrms' : 'Average bedrooms per house (e.g. 1.1)',
    'Population': 'Block population (e.g. 1000)',
    'AveOccup'  : 'Average household size (e.g. 3.0)',
    'Latitude'  : 'Latitude of block (32–42 for California)',
    'Longitude' : 'Longitude of block (-124 to -114 for California)',
}

def load_model(path='model.pkl'):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"ERROR: Model file '{path}' not found. Train the model first!")
        sys.exit(1)

def get_input(feature):
    default = DEFAULTS[feature]
    desc    = DESCRIPTIONS[feature]
    while True:
        try:
            raw = input(f"  {feature} ({desc}) [default={default}]: ").strip()
            return float(raw) if raw else default
        except ValueError:
            print("  Please enter a number.")

def main():
    print("\n" + "="*55)
    print("   CALIFORNIA HOUSE PRICE PREDICTOR")
    print("   Linear Regression Model — Task 1")
    print("="*55)

    model = load_model()
    print("\nEnter housing block details (press Enter to use defaults):\n")

    values = {f: get_input(f) for f in FEATURES}
    sample = pd.DataFrame([values])
    pred   = model.predict(sample)[0]

    print("\n" + "="*55)
    print(f"  PREDICTED MEDIAN HOUSE VALUE: ${pred*100:,.0f}")
    print(f"  (i.e. ${pred:.3f} in dataset units)")
    print("="*55)
    print("\nInput summary:")
    for k, v in values.items():
        print(f"  {k:<12}: {v}")

if __name__ == '__main__':
    main()
