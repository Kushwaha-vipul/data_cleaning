import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv('Titanic-Dataset.csv')

# Missing values handle
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df.drop(columns=['Cabin'], inplace=True)

# Encoding
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Numerical features scaling
scaler = StandardScaler()
num_features = ['Age', 'Fare']
df[num_features] = scaler.fit_transform(df[num_features])

# Drop unnecessary columns for ML
df.drop(columns=['PassengerId', 'Name', 'Ticket'], inplace=True)


print(df.head())
print(df.info())
df.to_csv("cleaned_titanic.csv", index=False)
