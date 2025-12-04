# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("C:/Users/madhu/Downloads/Advertising.csv")

# Display first few rows
print("First 5 rows of data:\n", data.head())

# Data info and description
print("\nData Info:")
print(data.info())
print("\nData Description:")
print(data.describe())
print("\nMissing values per column:")
print(data.isnull().sum())

# Fill missing values
data.ffill(inplace=True)

# ---------------- Create Categorical Column for Hue ---------------- #
# Example: Categorize TV spend
bins = [0, 100, 200, data['TV'].max()]
labels = ['Low', 'Medium', 'High']
data['TV_Category'] = pd.cut(data['TV'], bins=bins, labels=labels)

# ---------------- Feature Selection ---------------- #
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- Model Training ---------------- #
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# ---------------- Model Evaluation ---------------- #
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\nMean Squared Error: {mse}")
print(f"R-squared Score: {r2}")

comparison = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
print("\nActual vs Predicted (first 5 rows):")
print(comparison.head())

# ---------------- Visualization Menu ---------------- #
def show_graph(option):
    if option == '1':
        plt.figure(figsize=(10,6))
        sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
        plt.title('Correlation Heatmap')
        plt.show()
    elif option == '2':
        plt.figure(figsize=(10,6))
        sns.scatterplot(x='TV', y='Sales', hue='TV_Category', data=data, palette='Set1', s=100)
        plt.title('TV vs Sales by TV Category')
        plt.show()
    elif option == '3':
        plt.figure(figsize=(10,6))
        sns.scatterplot(x='Radio', y='Sales', hue='TV_Category', data=data, palette='Set2', s=100)
        plt.title('Radio vs Sales by TV Category')
        plt.show()
    elif option == '4':
        plt.figure(figsize=(10,6))
        sns.scatterplot(x='Newspaper', y='Sales', hue='TV_Category', data=data, palette='Set3', s=100)
        plt.title('Newspaper vs Sales by TV Category')
        plt.show()
    elif option == '5':
        plt.figure(figsize=(10,6))
        plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual', alpha=0.6)
        plt.scatter(range(len(y_test)), y_pred, color='red', label='Predicted', alpha=0.6)
        plt.title('Actual vs Predicted Sales (Sample Index)')
        plt.xlabel('Samples')
        plt.ylabel('Sales')
        plt.legend()
        plt.show()
    elif option == '6':
        plt.figure(figsize=(8,6))
        plt.scatter(y_test, y_pred, color='green', alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.title('Actual vs Predicted Sales')
        plt.xlabel('Actual Sales')
        plt.ylabel('Predicted Sales')
        plt.show()
    else:
        print("Invalid option! Please choose a number between 1-6.")

# ---------------- Menu ---------------- #
print("\nSelect which graph to display:")
print("1: Correlation Heatmap")
print("2: TV vs Sales (Hue by TV Category)")
print("3: Radio vs Sales (Hue by TV Category)")
print("4: Newspaper vs Sales (Hue by TV Category)")
print("5: Actual vs Predicted (Sample Index)")
print("6: Actual vs Predicted (Scatter)")

option = input("Enter the number of the graph you want to display: ")
show_graph(option)
