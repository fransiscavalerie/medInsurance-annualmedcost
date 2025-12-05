import joblib

def predict (data):
    clf = joblib.load("linear_regression_model.sav")
    return clf.predict(data)