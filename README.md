# NFL-game-predictor

A Python-based machine learning project that predicts NFL game outcomes using historical match data.

## Features

- Custom Elo rating system incorporating home-field advantage and margin of victory.
- Rolling averages of team scoring and defensive performance over previous games.
- Feature engineering using Elo differences, rest days, divisional games and playoff status.
- Logistic Regression and Histogram-based Gradient Boosting models.
- Time-based training and testing to evaluate performance on unseen seasons.
- Model evaluation using accuracy, log loss and Brier score.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Machine Learning

## Installation

Clone the repository:

```bash
git clone https://github.com/Sam-1Wilson/NFL-game-predictor.git
cd NFL-game-predictor
```

Install the required dependencies:

```bash
pip install numpy pandas scikit-learn
```

## Running the project

Run the following command:

```bash
python NFL_Predictor.py
```

The program automatically retrieves historical NFL game data, processes the dataset, trains and evaluates its prediction models, and generates predictions for upcoming fixtures.

