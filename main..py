import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df = pd.read_csv("data.csv")
print("\n===== ORIGINAL DATA =====")
print(df)

#STEP 1 : CORRELATION ANALYSIS
# CORRELATION MATRIX
df_numeric = df.select_dtypes(include=['number'])
correlation = df_numeric.corr(method='pearson')

print("\n===== CORRELATION MATRIX =====")
print(correlation)

# STEP 2: VISUALIZATION OF CORRELATION
# HEATMAP : create a mask for the upper triangle
mask = np.triu(np.ones_like(correlation, dtype=bool))
plt.figure(figsize=(12,8))
sns.heatmap(
    correlation,
    mask=mask,
    annot=True,
    cmap="coolwarm",
    linewidths=1
)
plt.title("Correlation Heatmap")
plt.show()

#STEP 3: PAIRPLOT
pairplot_data = df[[
    "Work_Experience",
    "Monthly_Salary",
    "Performance_Score",
    "Projects_Completed",
    "Job_Satisfaction"
]]
sns.pairplot(pairplot_data)
plt.show()

# STEP 4: STRONGEST RELATIONSHIPS
corr_matrix = correlation.unstack()

# Remove self correlations
corr_matrix = corr_matrix[corr_matrix != 1]

# Sort values
sorted_corr = corr_matrix.sort_values()

print("\n===== STRONGEST NEGATIVE RELATIONSHIP =====")
print(sorted_corr.head(1))

print("\n===== STRONGEST POSITIVE RELATIONSHIP =====")
print(sorted_corr.tail(1))