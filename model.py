import pickle
import numpy as np

class MedicalCostModel:
    def __init__(self, model_path="linear_regression_model.pkl"):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        self.feature_order = [
            'age', 'income', 'bmi', 
            'Smoker_Encoded', 'risk_score', 
            'chronic_count'
        ]

    def preprocess(self, age, income, bmi, smoker_encoded, risk_score, chronic_count):
        data = np.array([[age, income, bmi, smoker_encoded, risk_score, chronic_count]])
        return data

    def predict(self, age, income, bmi, smoker_encoded, risk_score, chronic_count):
        input_array = self.preprocess(age, income, bmi, smoker_encoded, risk_score, chronic_count)
        prediction = self.model.predict(input_array)[0]
        return prediction
