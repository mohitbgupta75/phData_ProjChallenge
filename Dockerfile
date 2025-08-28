FROM python:3.9-slim

WORKDIR /


# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .
COPY app/ ./app/
#COPY model/ ./model/
COPY data/ ./data/
#COPY mlruns/ ./mlruns/

# Run the script to train and register the model with MLflow



# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:5001/health || exit 1


# Set environment variables
#ENV MLFLOW_TRACKING_URI=http://localhost:5000
ENV MLFLOW_TRACKING_URI=file:///mlruns
ENV PYTHONPATH=/

# This happens at image build time
#RUN python create_model.py
#CMD ["python", "create_model.py"]

# RUN the model training and registration script during the build
# This creates the mlruns directory and registers the model
RUN python create_model.py

# A single, final CMD to serve the MLflow model.
# The --model-uri now points to the location within the container
CMD ["mlflow", "models", "serve", "--model-uri", "models:/sound_realty_housing_model/latest", "--host", "0.0.0.0", "--port", "5001", "--env-manager=local"]

# Expose ports for external access
EXPOSE 5000 5001

# Set the entry point to serve the MLflow model
#CMD ["mlflow", "models", "serve", "--model-uri", "models:/sound_realty_housing5_model/latest", "--host", "0.0.0.0", "--port", "8000"]
