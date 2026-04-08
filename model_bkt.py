import pandas as pd

# Load your reduced dataset
df = pd.read_csv("assistments_small.csv")

print(df.head())
print(df.shape)


# Fill numeric columns with mean
num_cols = [
    'hint_count',
    'attempt_count',
    'ms_first_response',
    'overlap_time',
    'position',
    'Average_confidence(FRUSTRATED)',
    'Average_confidence(CONFUSED)',
    'Average_confidence(CONCENTRATING)',
    'Average_confidence(BORED)'
]

for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())

# Fill skill_id with mode
df['skill_id'] = df['skill_id'].fillna(df['skill_id'].mode()[0])

# Drop only if critical columns missing
df = df.dropna(subset=['problem_id', 'correct'])

# Convert correct
df['correct'] = df['correct'].astype(int)

print("After cleaning:", df.shape)
df['ms_first_response'] = df['ms_first_response'] / 1000  # convert to seconds
for col in num_cols:
    df[col] = df[col].clip(lower=df[col].quantile(0.01),
                           upper=df[col].quantile(0.99))
df['skill_id'] = df['skill_id'].astype(int)
df = df.sort_values(by=['skill_id'])
def bkt_update(p, correct, T=0.2, G=0.25, S=0.1):
    if correct == 1:
        num = p * (1 - S)
        den = num + (1 - p) * G
    else:
        num = p * S
        den = num + (1 - p) * (1 - G)

    p = num / den
    p = p + (1 - p) * T
    return p
df['knowledge_prob'] = 0.0

for skill in df['skill_id'].unique():
    p = 0.3
    idx = df['skill_id'] == skill

    for i in df[idx].index:
        p = bkt_update(p, df.loc[i, 'correct'])
        df.loc[i, 'knowledge_prob'] = p
agg = df.groupby('problem_id').agg({
    'correct': 'mean',
    'knowledge_prob': 'mean',
    'hint_count': 'mean',
    'attempt_count': 'mean',
    'ms_first_response': 'mean',
    'overlap_time': 'mean',
    'position': 'mean',
    'Average_confidence(FRUSTRATED)': 'mean',
    'Average_confidence(CONFUSED)': 'mean',
    'Average_confidence(CONCENTRATING)': 'mean',
    'Average_confidence(BORED)': 'mean'
}).reset_index()


def label(acc):
    if acc > 0.8:
        return 0  # Easy
    elif acc > 0.5:
        return 1  # Medium
    else:
        return 2  # Hard

agg['difficulty'] = agg['correct'].apply(label)

from imblearn.over_sampling import SMOTE

# Separate features and target
X = agg.drop(['problem_id', 'difficulty', 'correct'], axis=1)
y = agg['difficulty']

# Apply SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)



from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

from xgboost import XGBClassifier

model = XGBClassifier(eval_metric='mlogloss')
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))







