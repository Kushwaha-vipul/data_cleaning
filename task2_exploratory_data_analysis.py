import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

#  Load cleaned dataset
df = pd.read_csv('cleaned_titanic.csv')

# Summary statistics
print(df.describe())
print(df.info())

#  Histogram - Age Distribution
sns.histplot(df['Age'], bins=30)
plt.title('Age Distribution')
plt.xlabel('Age (scaled)')
plt.ylabel('Count')
plt.show()

#  Boxplot - Fare distribution
sns.boxplot(x=df['Fare'])
plt.title('Fare Boxplot')
plt.xlabel('Fare (scaled)')
plt.show()

#  Correlation matrix heatmap
corr = df.corr()
plt.figure(figsize=(10,7))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

#  Pairplot for numeric features
sns.pairplot(df.select_dtypes(include=['float64', 'int64']))
plt.suptitle('Pairplot of Numeric Features', y=1.02)
plt.show()

#  Interactive Histogram using Plotly
fig = px.histogram(df, x='Age', nbins=30, title='Age Distribution Interactive')
fig.show()
