from dagster import op, job, get_dagster_logger
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


@op
def fetch_data():
    logger = get_dagster_logger()
    data = yf.download(
        "HDFCBANK.NS",
        start="2020-01-01",
        end="2024-01-01"
    )
    data.reset_index(inplace=True)
    logger.info("HDFC Bank stock data fetched from YFinance")
    return data


@op
def eda(data: pd.DataFrame):
    plt.figure(figsize=(10,4))
    plt.plot(data["Date"], data["Close"])
    plt.title("HDFC Bank Close Price")
    plt.show()

    sns.histplot(data["Close"], kde=True)
    plt.title("Close Price Distribution")
    plt.show()

    return data


@op
def feature_engineering(data: pd.DataFrame):
    data["Return"] = data["Close"].pct_change()
    data["Target"] = (data["Return"] > 0).astype(int)
    data = data.dropna()

    X = data[["Open", "High", "Low", "Close", "Volume"]]
    y = data["Target"]

    return train_test_split(X, y, test_size=0.2, random_state=42)


@op
def decision_tree(split_data):
    X_train, X_test, y_train, y_test = split_data
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print("Decision Tree Accuracy:", acc)
    return acc


@op
def knn(split_data):
    X_train, X_test, y_train, y_test = split_data
    model = KNeighborsClassifier()
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print("KNN Accuracy:", acc)
    return acc


@op
def logistic_regression(split_data):
    X_train, X_test, y_train, y_test = split_data
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print("Logistic Regression Accuracy:", acc)
    return acc


@op
def random_forest(split_data):
    X_train, X_test, y_train, y_test = split_data
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print("Random Forest Accuracy:", acc)
    return acc


@job
def stock_ml_pipeline():
    data = fetch_data()
    eda_data = eda(data)
    split = feature_engineering(eda_data)

    decision_tree(split)
    knn(split)
    logistic_regression(split)
    random_forest(split)


if __name__ == "__main__":
    start = time.time()
    stock_ml_pipeline.execute_in_process()
    end = time.time()
    print("Total Runtime WITH Dagster:", round(end - start, 2), "seconds")
