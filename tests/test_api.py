import requests
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# URL of the MLflow serving endpoint
#url = "http://localhost:80/invocations"
url = "http://localhost:5001/invocations"

# Headers for the HTTP request, specifying JSON content
headers = {
    "Content-Type": "application/json"
}

# Sample data for a single house, in the 'dataframe_records' format.
# This data should match the features in your PredictionRequest schema.
# The `zipcode` is required for the `SoundRealtyModelWrapper` to fetch
# the demographic data internally.
data = {
    "dataframe_records": [
        {
            "bedrooms": 3,
            "bathrooms": 2.5,
            "sqft_living": 2000,
            "sqft_lot": 5000,
            "floors": 2.0,
            "waterfront": 0,
            "view": 0,
            "condition": 3,
            "grade": 8,
            "sqft_above": 2000,
            "sqft_basement": 0,
            "yr_built": 1990,
            "yr_renovated": 0,
            "zipcode": "98103",
            "lat": 47.6561,
            "long": -122.355,
            "sqft_living15": 1900,
            "sqft_lot15": 5500,
            "model_type": "rf",   # rf or "knn", default = knn
            "mode": "minimal"
        }
    ]
}

def call_mlflow_api():
    """Sends a POST request to the MLflow model serving endpoint."""
    try:
        logger.info(f"Sending request to {url}")
        response = requests.post(url, headers=headers, data=json.dumps(data))
        #print (response.json())
        
        # Check if the request was successful
        response.raise_for_status()
        
        # Print the response
        logger.info(f"Status Code: {response.status_code}")
        
        # The MLflow server returns a JSON object with a single "predictions" key
        # containing the results as a list.
        predictions = response.json().get("predictions", [])
        print (predictions)
        
        if predictions:
            prediction = predictions[0]['prediction']
            logger.info(f"Prediction received successfully!")
            print("-" * 50)
            print(f"Predicted House Price: ${prediction:,.2f}")
            print("-" * 50)
        else:
            logger.warning("No predictions found in the response.")
            print(f"Full response: {response.json()}")
        
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Error calling the API: {e}")
        logger.error("Make sure the MLflow server is running and accessible.")
        logger.error("You can start it with: mlflow models serve -m 'models:/sound_realty_pyfunc_model/latest' -p 5000")
        
if __name__ == "__main__":
    call_mlflow_api()

