# Iris Flower Classification API

This is a FastAPI application for classifying Iris flowers using a trained RandomForest model. The API exposes endpoints for health checks, predictions, and model metadata.

---

## Problem Description

The Iris dataset is a classic in machine learning, used for classifying iris flowers into three species based on sepal and petal measurements. This API provides a simple interface to classify iris flower samples using a RandomForest classifier.

---

## Model Choice

RandomForest was chosen due to its robustness, accuracy, and ease of training for classification problems. It handles feature interactions well and generally performs reliably on tabular data like the Iris dataset.

---

## Features

- **GET /** — Health check endpoint to verify API is running.
- **POST /predict** — Accepts flower measurements and returns predicted species.
- **GET /model-info** — Returns metadata about the model (type, problem type, features, classes).

---

## Installation & Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/iris-rf-api.git
   cd iris-rf-api
