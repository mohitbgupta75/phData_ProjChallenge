import json
import pathlib
import pickle
from typing import List
from typing import Tuple

import pandas as pd
import pandas 
from sklearn import model_selection, neighbors, pipeline, preprocessing, ensemble, metrics
from mlflow.pyfunc import PythonModel, PythonModelContext
from datetime import datetime


import mlflow
#import mlflow.sklearn

from app.services.data_service import DataService


class HousePricePredictor(PythonModel):
    def load_context(self, context: PythonModelContext):
        
        #self.pipeline = pickle.load(open(context.artifacts["pipeline"], "rb"))
        self.knn_pipeline = pickle.load(open(context.artifacts["knn_pipeline"], "rb"))
        self.rf_pipeline = pickle.load(open(context.artifacts["rf_pipeline"], "rb"))
        
        with open(context.artifacts["features"], "r") as f:
            self.features = json.load(f)
        self.data_service = DataService()

    def predict(self, context: PythonModelContext, model_input: pd.DataFrame):
        """
        Supports two modes:
        - Full mode: full feature set (like future_unseen_examples.csv).
        - Minimal mode: only minimal housing features + zipcode (+ optional model_type).
        """
        combined_data = []
        for _, row in model_input.iterrows():
            house_data = row.to_dict()

            # Extract model_type if provided
            mode = house_data.pop("mode", "minimal")   # default to minimal
            model_type = house_data.pop("model_type", "knn")

            if mode == "minimal":
                # Add demographics using zipcode
                zipcode = house_data.get("zipcode")
                demographics = self.data_service.get_demographics(house_data.get("zipcode"))
                features = house_data.copy()
                features.update(demographics)

                if "zipcode" in features:
                    del features["zipcode"]

                # Order features consistently
                ordered_features = {f: features.get(f, 0.0) for f in self.features}
            else:
                # Full input: assume demographics already included
                if "zipcode" in house_data:
                    del house_data["zipcode"]
                ordered_features = {f: house_data.get(f, 0.0) for f in self.features}
                            
            combined_data.append((ordered_features, model_type))

        # Build DataFrame of house features
        input_df = pd.DataFrame([row[0] for row in combined_data])
        model_types = [row[1] for row in combined_data]

        # Predict with the chosen model
        predictions = []
        for i, row in input_df.iterrows():
            if model_types[i] == "knn":
                pred = self.rf_pipeline.predict(row.to_frame().T)[0]
            else:
                pred = self.knn_pipeline.predict(row.to_frame().T)[0]


            # Build metadata-rich response
            response = {
                "prediction": pred,
                "metadata": {
                    "model_type": model_type,
                    "zipcode": zipcode,
                    "timestamp": datetime.now(),
                    "num_features_used": len(self.features)
                }
            }

            predictions.append(response)

        return predictions
    

SALES_PATH = "data/kc_house_data.csv"  # path to CSV with home sale data
DEMOGRAPHICS_PATH = "data/kc_house_data.csv"  # path to CSV with demographics
# List of columns (subset) that will be taken from home sale data
SALES_COLUMN_SELECTION = [
    'price', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
    'sqft_above', 'sqft_basement', 'zipcode'
]
OUTPUT_DIR = "model"  # Directory where output artifacts will be saved


def load_data(
    sales_path: str, demographics_path: str, sales_column_selection: List[str]
) -> Tuple[pandas.DataFrame, pandas.Series]:
    """Load the target and feature data by merging sales and demographics.

    Args:
        sales_path: path to CSV file with home sale data
        demographics_path: path to CSV file with home sale data
        sales_column_selection: list of columns from sales data to be used as
            features

    Returns:
        Tuple containg with two elements: a DataFrame and a Series of the same
        length.  The DataFrame contains features for machine learning, the
        series contains the target variable (home sale price).

    """
    data = pandas.read_csv(sales_path,
                           usecols=sales_column_selection,
                           dtype={'zipcode': str})
    demographics = pandas.read_csv("data/zipcode_demographics.csv",
                                   dtype={'zipcode': str})

    merged_data = data.merge(demographics, how="left",
                             on="zipcode").drop(columns="zipcode")
    # Remove the target variable from the dataframe, features will remain
    y = merged_data.pop('price')
    x = merged_data

    return x, y




def main():
    """Load data, train model, and export artifacts."""
    x, y = load_data(SALES_PATH, DEMOGRAPHICS_PATH, SALES_COLUMN_SELECTION)
    x_train, _x_test, y_train, _y_test = model_selection.train_test_split(
        x, y, random_state=42)

    # Train two minimal-feature models
    knn_model = pipeline.make_pipeline(
        preprocessing.RobustScaler(),
        neighbors.KNeighborsRegressor()
    ).fit(x_train, y_train)

    rf_model = pipeline.make_pipeline(
        preprocessing.RobustScaler(),
        ensemble.RandomForestRegressor(n_estimators=100, random_state=42)
    ).fit(x_train, y_train)

    # ---- Evaluate performance ----
    def evaluate(model, name):

        y_pred_train = model.predict(x_train)
        r2_train = metrics.r2_score(y_train, y_pred_train)
        rmse_train = metrics.mean_squared_error(y_train, y_pred_train, squared=False)
        mae_train = metrics.mean_absolute_error(y_train, y_pred_train)

        print(f"\n{name} training performance -------------:")
        print(f"  R2   = {r2_train:.3f}")
        print(f"  RMSE = {rmse_train:.3f}")
        print(f"  MAE  = {mae_train:.3f}")        

        y_pred = model.predict(_x_test)
        r2 = metrics.r2_score(_y_test, y_pred)
        rmse = metrics.mean_squared_error(_y_test, y_pred, squared=False)
        mae = metrics.mean_absolute_error(_y_test, y_pred)

        print(f"\n{name} performance:")
        print(f"  R2   = {r2:.3f}")
        print(f"  RMSE = {rmse:.3f}")
        print(f"  MAE  = {mae:.3f}")

        # Log metrics to MLflow
        mlflow.log_metric(f"{name}_r2", r2)
        mlflow.log_metric(f"{name}_rmse", rmse)
        mlflow.log_metric(f"{name}_mae", mae)

    output_dir = pathlib.Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    

    # Output model artifacts: pickled model and JSON list of features
    pickle.dump(knn_model, open(output_dir / "knn_model.pkl", "wb"))
    pickle.dump(rf_model, open(output_dir / "rf_model.pkl", "wb"))
    json.dump(list(x_train.columns),
              open(output_dir / "model_features.json", 'w'))
    
    
    #mlflow.set_tracking_uri("http://localhost:5000")
    #mlflow.set_registry_uri("http://localhost:5000")
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("sound_realty_housing")    
    
    #mlflow.set_tracking_uri("file:./mlruns")
    #mlflow.set_experiment("housing_price_prediction")

    evaluate(knn_model, "knn")
    evaluate(rf_model, "rf")    

    mlflow.pyfunc.log_model(
        python_model=HousePricePredictor(),
        artifacts={
            "knn_pipeline": str(output_dir / "knn_model.pkl"),
            "rf_pipeline": str(output_dir / "rf_model.pkl"),
            "features": str(output_dir / "model_features.json")
        },
        artifact_path="model", # artifact_path="model",
        registered_model_name="sound_realty_housing_model"
    )    




if __name__ == "__main__":
    main()
