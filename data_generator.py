import pandas as pd
import numpy as np

def generate_data(num_samples=1000):
    np.random.seed(42)

    data = {
        'Age': np.random.randint(18, 80, num_samples),
        'Gender': np.random.choice(['Male', 'Female', 'Other'], num_samples, p=[0.48, 0.48, 0.04]),
        'Sleep Duration': np.random.uniform(4.0, 10.0, num_samples).round(1),
        'Stress Level': np.random.randint(1, 11, num_samples),
        'Physical Activity Level': np.random.choice(['Low', 'Medium', 'High'], num_samples, p=[0.3, 0.5, 0.2]),
        'Heart Rate': np.random.randint(55, 100, num_samples),
        'BMI Category': np.random.choice(['Underweight', 'Normal', 'Overweight', 'Obese'], num_samples, p=[0.05, 0.45, 0.3, 0.2]),
        'Daily Steps': np.random.randint(2000, 15000, num_samples)
    }

    df = pd.DataFrame(data)

    # Calculate Sleep Quality Score based on other features to create a realistic relationship
    def calculate_sleep_quality(row):
        score = 5.0 # Base score

        # Sleep duration impact
        if 7 <= row['Sleep Duration'] <= 9:
            score += 2
        elif row['Sleep Duration'] < 6:
            score -= 2

        # Stress level impact
        score -= (row['Stress Level'] - 5) * 0.4

        # Physical activity impact
        if row['Physical Activity Level'] == 'Medium':
            score += 1
        elif row['Physical Activity Level'] == 'High':
            score += 0.5 # Might be too tired or overtrained

        # BMI impact
        if row['BMI Category'] == 'Normal':
            score += 1
        elif row['BMI Category'] == 'Obese':
            score -= 1.5

        # Heart rate impact (lower resting HR is usually better)
        if row['Heart Rate'] < 65:
            score += 0.5
        elif row['Heart Rate'] > 85:
            score -= 1

        # Bound the score between 1 and 10
        return round(max(1.0, min(10.0, score)), 1)

    df['Sleep Quality Score'] = df.apply(calculate_sleep_quality, axis=1)

    # Inject intentional missing values
    for col in ['Sleep Duration', 'Heart Rate', 'Daily Steps']:
        # Select 5% random indices to set as NaN
        missing_indices = np.random.choice(df.index, size=int(num_samples * 0.05), replace=False)
        df.loc[missing_indices, col] = np.nan

    return df

if __name__ == "__main__":
    df = generate_data(1000)
    df.to_csv('sleep_data.csv', index=False)
    print("Successfully generated 'sleep_data.csv' with 1000 samples and intentional missing values.")
