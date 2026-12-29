import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

class Clipper(BaseEstimator, TransformerMixin):
    # batas persentil 1 dan 99 dipelajari hanya dari data latih
    def __init__(self, cols=("BMI", "SleepTime")):
        self.cols = cols
    def fit(self, X, y=None):
        self.bounds_ = {c: (X[c].quantile(0.01), X[c].quantile(0.99)) for c in self.cols}
        return self
    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X

NUM = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
AGE = ["18-24","25-29","30-34","35-39","40-44","45-49","50-54","55-59","60-64","65-69","70-74","75-79","80 or older"]
GEN = ["Poor","Fair","Good","Very good","Excellent"]
BIN = ["Smoking","AlcoholDrinking","Stroke","DiffWalking","PhysicalActivity","Asthma","KidneyDisease","SkinCancer"]
NOM = {"Sex": ["Female","Male"],
       "Race": ["American Indian/Alaskan Native","Asian","Black","Hispanic","Other","White"],
       "Diabetic": ["No","No, borderline diabetes","Yes","Yes (during pregnancy)"]}

def make_preprocessor():
    ord_step = Pipeline([("enc", OrdinalEncoder(categories=[AGE, GEN])), ("sc", StandardScaler())])
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("ord", ord_step, ["AgeCategory", "GenHealth"]),
        ("bin", OrdinalEncoder(categories=[["No","Yes"]]*len(BIN)), BIN),
        ("nom", OneHotEncoder(categories=list(NOM.values()), sparse_output=False), list(NOM))])
