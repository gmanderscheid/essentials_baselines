import pandas as pd 
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def get_basic_preprocess(df, target_name):

    X = df.select_dtypes(exclude="object")
    if target_name in X.columns:
        X.drop(target_name, axis=1, inplace=True)
    y = df[target_name]
    n_features_droped = len(df.columns) - len(X.columns)
    print(f"features droped : {n_features_droped}")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    le = LabelEncoder()

    y_train = le.fit_transform(y_train)
    y_test = le.transform(y_test)
    return X_train, X_test, y_train, y_test

def get_classification_scores(X_train, X_test, y_train, y_test, model):

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_scores = [f1_score(y_train, y_train_pred), recall_score(y_train, y_train_pred)]
    test_scores = [f1_score(y_test, y_test_pred), recall_score(y_test, y_test_pred)]

    return pd.DataFrame([train_scores, test_scores]).T.rename(columns={0: "train", 1:"test"}, index={0:"f1", 1:"recall"})

def get_feature_scores(feature_scores, feature_names):

    temp = pd.DataFrame(feature_scores, columns=["score"])
    temp["feature"] = feature_names
    return temp.sort_values(by="score", ascending=False)
