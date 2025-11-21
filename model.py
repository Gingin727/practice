import pandas as pd
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
class Model:
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = RandomForestClassifier()
        self.X_train, self.X_test, self.y_train, self.y_test = self.load_and_split_data()

    def load_and_split_data(self):
        data = pd.read_csv(self.data_path)
        X = data.drop('target', axis=1)
        y = data['target']
        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train(self):
        self.model.fit(self.X_train, self.y_train)

    def evaluate(self):
        predictions = self.model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, predictions)
        return accuracy
    
if __name__ == "__main__":
    model = Model('data.csv')
    model.train()
    accuracy = model.evaluate()
    print(f'Model Accuracy: {accuracy}')

# --- IGNORE ---
# This is a sample model implementation for demonstration purposes.
# It includes data loading, training, and evaluation functionalities.
