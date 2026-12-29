MODULE 5 – EXPERIMENT 5(b): CREATING A CONTINUAL LEARNING MODEL

Project files
- continual_recommender.py : River matrix-factorisation recommender with online updates
- requirements.txt         : Python dependencies
- ml-100k/                 : create this folder by extracting the MovieLens 100K ZIP

DATASET SETUP
1. Download MovieLens 100K from:
   https://files.grouplens.org/datasets/movielens/ml-100k.zip
2. Extract the ZIP inside this project folder.
3. Confirm these paths exist:
   ml-100k/u.data
   ml-100k/u.item

WINDOWS POWERSHELL (Python 3.12 recommended)
1. py -3.12 -m venv mlops_env
2. .\mlops_env\Scripts\Activate.ps1
   If blocked:
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\mlops_env\Scripts\Activate.ps1
3. python -m pip install --upgrade pip
4. pip install -r requirements.txt
5. python continual_recommender.py
6. In a second terminal, activate the same environment and run:
   python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
7. Open http://127.0.0.1:5000 and select exp5b-continual-learning.

WHAT THE PROGRAM DOES
- Sorts MovieLens ratings by timestamp.
- Trains a River BiasedMF recommender on the first 80% of interactions.
- Compares a frozen model with an online model on the later 20%.
- Predicts first, measures error, then updates the online model with each rating.
- Logs rolling MAE values to MLflow and prints five recommendations for user 196.

MovieLens 100K contains explicit ratings, not a live click stream. The later ratings are used to
simulate incoming interactions. MAE values and recommended titles depend on the actual run.
