import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib
from matplotlib.ticker import ScalarFormatter
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

df = pd.read_csv('../data/fire.csv')

display(df.head())

# Box Plot of GIS Calculated Acres to Identify Outliers

plt.figure(figsize=(12, 8))

sns.boxplot(y=df['GIS Calculated Acres'], color='mediumseagreen',
            flierprops=dict(marker='o', markerfacecolor='red', markersize=8, alpha=0.7))
plt.title('Box Plot of GIS Calculated Acres to Identify Outliers')
plt.ylabel('GIS Calculated Acres')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Raw Categories Display

bins = [0, 100, 1000, 10000, float('inf')]
labels = ['Small', 'Medium', 'Large', 'Very Large']

df['Size Classification'] = pd.cut(df['GIS Calculated Acres'], bins=bins, labels=labels, right=False)

display(df[['GIS Calculated Acres', 'Size Classification']].head())

bins = [0, 0.25, 10, 100, 300, 1000, 5000, float('inf')]

labels = ['Class A', 'Class B', 'Class C', 'Class D', 'Class E', 'Class F', 'Class G']

df['Fire Class'] = pd.cut(df['GIS Calculated Acres'],
                          bins=bins,
                          labels=labels,
                          include_lowest=True)

print("NWCG Class Distribution:")
print(df['Fire Class'].value_counts().sort_index())

# Alarm Date Output

df['Alarm Date'] = pd.to_datetime(df['Alarm Date'], errors='coerce')
df['Containment Date'] = pd.to_datetime(df['Containment Date'], errors='coerce')

df['Containment Duration'] = df['Containment Date'] - df['Alarm Date']

df['Containment Duration Days'] = df['Containment Duration'].dt.days

print("DataFrame head with 'Containment Duration Days':")
display(df[['Alarm Date', 'Containment Date', 'Containment Duration Days']].head())

# Distribution of Fire Containment Duration Visualization

plt.figure(figsize=(10, 6))

plot_data = df['Containment Duration Days'].dropna()
plot_data = plot_data[plot_data > 0]

sns.histplot(plot_data, bins=30, kde=True, color='red', log_scale=True)

plt.gca().xaxis.set_major_formatter(ScalarFormatter())
plt.xticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
plt.title('Distribution of Fire Containment Duration (Log Scale)')
plt.xlabel('Containment Duration (Days)')
plt.ylabel('Number of Fires')
plt.grid(axis='both', linestyle='--', alpha=0.5)
plt.show()

# Fire Size vs Duration Visualization

plt.figure(figsize=(12, 8))

ax = sns.regplot(data=df, x='Containment Duration Days', y='GIS Calculated Acres',
                 scatter_kws={'alpha':0.3, 'color':'royalblue'},
                 line_kws={'color':'red'}, truncate=False)

plt.xlim(-1, 60)
plt.ylim(-100, 5000) 

plt.title('Fire Size vs. Duration (Focusing on Majority of Incidents)', fontsize=15)
plt.xlabel('Containment Duration (Days)')
plt.ylabel('GIS Calculated Acres')

plt.text(5, 4500, '*Note: Extreme outliers (Mega-fires) are outside this view*',
         fontsize=10, color='darkred', bbox=dict(facecolor='white', alpha=0.5))

plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# Size Category Relationship Data

temp_df = df[['Containment Duration Days', 'Size Classification']].dropna()

X = temp_df[['Containment Duration Days']]
y = temp_df['Size Classification']

clf = DecisionTreeClassifier(max_depth=3)
clf.fit(X, y)
y_pred = clf.predict(X)

overall_f1 = f1_score(y, y_pred, average='weighted')

print(f"Overall Standardized Relationship (F1-Score): {overall_f1:.4f}")
print("\nBreakdown by Category:")
print(classification_report(y, y_pred))

temp_df = df[['Containment Duration Days', 'GIS Calculated Acres']].dropna()

X = temp_df[['Containment Duration Days']]
y = temp_df['GIS Calculated Acres']

reg = DecisionTreeRegressor(max_depth=3)
reg.fit(X, y)
y_pred = reg.predict(X)

overall_r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

print(f"--- Training Results ---")
print(f"Relationship Strength (R² Score): {max(0, overall_r2):.4f}")
print(f"Average Error (MAE): {mae:.2f} acres")

# Fire Size Distribution Visualization

plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='Size Classification', palette='inferno', order=df['Size Classification'].value_counts().index)
plt.title('Distribution of Fire Size Classifications')
plt.xlabel('Size Classification')
plt.ylabel('Number of Fires')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Sum of GIS Calculated Acres by Fire Size Classification Visualization

acres_by_size = df.groupby('Size Classification')['GIS Calculated Acres'].sum().reset_index()

category_order = ['Small', 'Medium', 'Large', 'Very Large']
acres_by_size['Size Classification'] = pd.Categorical(acres_by_size['Size Classification'], categories=category_order, ordered=True)
acres_by_size = acres_by_size.sort_values('Size Classification')

plt.figure(figsize=(10, 6))
sns.barplot(x='Size Classification', y='GIS Calculated Acres', data=acres_by_size, palette='viridis')
plt.title('Sum of GIS Calculated Acres by Fire Size Classification')
plt.xlabel('Fire Size Classification')
plt.ylabel('Total GIS Calculated Acres')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Fires by Month Visualization

month_names = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
               7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
df['Month Name'] = df['Month'].map(month_names)

plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='Month Name', palette='rocket', order=month_names.values())
plt.title('Number of Fires by Month')
plt.xlabel('Month')
plt.ylabel('Number of Fires')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Fires by Day of the Week Visualization

day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
df['Day of Week Name'] = df['Day of Week'].map(day_names)

plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Day of Week Name', palette='plasma', order=day_names.values())
plt.title('Number of Fires by Day of the Week')
plt.xlabel('Day of Week')
plt.ylabel('Number of Fires')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Fires by Year Visualization

plt.figure(figsize=(12, 6))
ax = sns.countplot(data=df, x='Year', palette='viridis')
plt.title('Number of Fires by Year')
plt.xlabel('Year')
plt.ylabel('Number of Fires')

years = sorted(df['Year'].unique())

ax.set_xticks(range(0, len(years), 5))
ax.set_xticklabels([int(years[i]) for i in range(0, len(years), 5)], rotation=45, fontsize='x-small')

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Fire Size by Agency Visualization

plt.figure(figsize=(14, 7))
sns.boxplot(data=df, x='Agency', y='GIS Calculated Acres', hue='Agency', palette='viridis',
            flierprops=dict(marker='o', markerfacecolor='blue', markersize=5, alpha=0.8))
plt.title('Fire Size Distribution by Agency')
plt.xlabel('Agency')
plt.ylabel('GIS Calculated Acres')
plt.xticks(rotation=90, fontsize='small')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Cause Key Mapping

cause_key = {
    1: 'Lightning', 2: 'Equipment Use', 3: 'Smoking',
    4: 'Campfire', 5: 'Debris Burning', 6: 'Railroad',
    7: 'Arson', 8: 'Playing with Fire', 9: 'Misc',
    10: 'Vehicle', 11: 'Power Line', 14: 'Undetermined'
}

df['Cause Name'] = df['Cause'].map(cause_key)

print(df[['Cause', 'Cause Name']].head())

# Number of Fires by Cause Visualization

plt.figure(figsize=(14, 7))

sns.countplot(data=df, y='Cause Name', order=df['Cause Name'].value_counts().index, palette='magma')
plt.title('Number of Fires by Cause')
plt.xlabel('Number of Fires')
plt.ylabel('Fire Cause')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Predictors R-Squared Values

target = 'GIS Calculated Acres'
features = ['Year', 'Day of Week', 'Season', 'Month', 'Cause']
results = {}

temp_df = df.dropna(subset=[target] + features)

for col in features:
    temp_model = DecisionTreeRegressor(max_depth=3)

    temp_model.fit(temp_df[[col]], temp_df[target])
    preds = temp_model.predict(temp_df[[col]])


    score = r2_score(temp_df[target], preds)
    results[col] = score

print("Predictive Strength (R² Score, 0 to 1):")
for feat, val in sorted(results.items(), key=lambda x: x[1], reverse=True):

    display_val = max(0, val)
    print(f"{feat}: {display_val:.4f}")

# Simple Regression

target = 'GIS Calculated Acres'
features = ['Year', 'Day of Week', 'Month', 'Cause']

temp_df = df.dropna(subset=[target] + features)


combined_model = DecisionTreeRegressor(max_depth=5)
combined_model.fit(temp_df[features], temp_df[target])


preds = combined_model.predict(temp_df[features])
combined_score = r2_score(temp_df[target], preds)

print("--- Combined Model Analysis ---")
print(f"Features used: {features}")
print(f"Combined R² Score: {max(0, combined_score):.4f}")

# Simple Classification

target = 'Size Classification'
features = ['Year', 'Day of Week', 'Month', 'Cause']

temp_df = df.dropna(subset=[target] + features)

combined_clf = DecisionTreeClassifier(max_depth=5, class_weight='balanced')
combined_clf.fit(temp_df[features], temp_df[target])

preds = combined_clf.predict(temp_df[features])

combined_f1 = f1_score(temp_df[target], preds, average='weighted')

print("--- Combined Classification Model Analysis ---")
print(f"Features used: {features}")
print(f"Combined Weighted F1-Score: {combined_f1:.4f}")
print("\nDetailed Performance Report:")
print(classification_report(temp_df[target], preds))

# Random Forest Classification

target = 'Size Classification'
features = ['Year', 'Day of Week', 'Month', 'Cause', 'Agency']


temp_df = df.dropna(subset=[target] + features).copy()
X = pd.get_dummies(temp_df[features], columns=['Agency'])
y = temp_df[target]

rf_model = RandomForestClassifier(n_estimators=100,
                                  max_depth=10,
                                  class_weight='balanced',
                                  random_state=42)

rf_model.fit(X, y)

preds = rf_model.predict(X)
f1 = f1_score(y, preds, average='weighted')

print(f"--- Random Forest Analysis ---")
print(f"Weighted F1-Score: {f1:.4f}")
print("\nDetailed Performance Report:")
print(classification_report(y, preds))

importances = pd.Series(rf_model.feature_importances_, index=X.columns)
print("\nTop 5 Most Important Features:")
print(importances.sort_values(ascending=False).head(5))

# Classification Confusion Matrix Visualization

cm_labels = ['Small', 'Medium', 'Large', 'Very Large']
cm = confusion_matrix(y, preds, labels=cm_labels)

plt.figure(figsize=(10, 7))
sns.set_theme(style="white")

sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=cm_labels,
            yticklabels=cm_labels)

plt.xlabel('Predicted Classification')
plt.ylabel('Actual Classification')
plt.title('Wildfire Size Prediction: Confusion Matrix')
plt.show()

# Random Forest Regression

target = 'GIS Calculated Acres'
features = ['Year', 'Day of Week', 'Month', 'Cause', 'Agency']

temp_df = df.dropna(subset=[target] + features).copy()
X = pd.get_dummies(temp_df[features], columns=['Agency'])
y = temp_df[target]

rf_regressor = RandomForestRegressor(n_estimators=100,
                                     max_depth=10,
                                     random_state=42)

rf_regressor.fit(X, y)

preds = rf_regressor.predict(X)
r2 = r2_score(y, preds)
mae = mean_absolute_error(y, preds)

print(f"--- Random Forest Regression Analysis ---")
print(f"R² Score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f} acres")

importances = pd.Series(rf_regressor.feature_importances_, index=X.columns)
print("\nTop 5 Most Important Features for Acreage:")
print(importances.sort_values(ascending=False).head(5))

# Model Outputs for Prediction Tool

joblib.dump(rf_model, 'rf_classifier.pkl')
joblib.dump(rf_regressor, 'rf_regressor.pkl')
joblib.dump(mae, 'mae_value.pkl')
joblib.dump(list(X.columns), 'model_columns.pkl')

print("Files ouputted. Current columns saved:", X.columns.tolist())
