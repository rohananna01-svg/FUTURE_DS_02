"""
ChurnSight — ML Churn Prediction Model
Trains a Random Forest classifier on synthetic customer data.
Export: model/churn_model.pkl
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix, 
    ConfusionMatrixDisplay
)
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Generate Synthetic Training Data
# ─────────────────────────────────────────────

def generate_data(n=2000, seed=42):
    np.random.seed(seed)
    
    plans = ['Starter', 'Growth', 'Pro', 'Enterprise']
    industries = ['SaaS', 'E-commerce', 'Healthcare', 'Finance', 'Education', 'Retail', 'Media']
    
    data = []
    for _ in range(n):
        plan = np.random.choice(plans, p=[0.35, 0.30, 0.25, 0.10])
        industry = np.random.choice(industries)
        usage_score = np.clip(np.random.normal(60, 20), 0, 100)
        login_freq = np.clip(np.random.normal(3.5, 1.5), 0.1, 10)
        support_tickets = np.random.randint(0, 16)
        tenure_days = np.random.randint(30, 600)
        nps_score = np.clip(np.random.normal(6, 2), 0, 10)
        feature_adoption = np.clip(np.random.normal(50, 25), 0, 100)
        
        # Churn probability
        p = 0.15
        if plan == 'Starter': p += 0.18
        elif plan == 'Enterprise': p -= 0.10
        if usage_score < 30: p += 0.22
        elif usage_score > 70: p -= 0.12
        if login_freq < 1: p += 0.25
        elif login_freq < 2: p += 0.10
        if support_tickets > 8: p += 0.15
        if tenure_days < 90: p += 0.12
        elif tenure_days > 365: p -= 0.10
        if nps_score < 5: p += 0.12
        if feature_adoption < 25: p += 0.10
        
        churned = int(np.random.random() < np.clip(p, 0.02, 0.95))
        
        data.append({
            'plan': plan,
            'industry': industry,
            'usage_score': round(usage_score, 1),
            'login_frequency': round(login_freq, 2),
            'support_tickets': support_tickets,
            'tenure_days': tenure_days,
            'nps_score': round(nps_score, 1),
            'feature_adoption': round(feature_adoption, 1),
            'churned': churned
        })
    
    return pd.DataFrame(data)


# ─────────────────────────────────────────────
# Train Model
# ─────────────────────────────────────────────

def train(df):
    print("=" * 55)
    print("  ChurnSight  ·  ML Model Training")
    print("=" * 55)
    print(f"\n  Dataset: {len(df)} rows | Churn rate: {df['churned'].mean():.1%}\n")
    
    # Encode categoricals
    le_plan = LabelEncoder()
    le_ind = LabelEncoder()
    df['plan_enc'] = le_plan.fit_transform(df['plan'])
    df['industry_enc'] = le_ind.fit_transform(df['industry'])
    
    features = [
        'plan_enc', 'industry_enc', 'usage_score', 'login_frequency',
        'support_tickets', 'tenure_days', 'nps_score', 'feature_adoption'
    ]
    X = df[features]
    y = df['churned']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Gradient Boosting
    model = GradientBoostingClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.08,
        subsample=0.85, min_samples_leaf=20, random_state=42
    )
    model.fit(X_train, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
    
    print("  Performance Metrics")
    print("  " + "─" * 40)
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  CV AUC   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=['Retained','Churned'], indent=2))
    
    # Feature importances
    importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
    print("  Feature Importances")
    print("  " + "─" * 40)
    for feat, imp in importances:
        bar = '█' * int(imp * 40)
        print(f"  {feat:<22} {bar} {imp:.3f}")
    
    # Save artifacts
    artifacts = {
        'model': model,
        'label_encoder_plan': le_plan,
        'label_encoder_industry': le_ind,
        'features': features,
        'auc': auc,
        'cv_mean': cv_scores.mean()
    }
    
    with open('model/churn_model.pkl', 'wb') as f:
        pickle.dump(artifacts, f)
    
    # Save metadata
    meta = {
        'model_type': 'GradientBoostingClassifier',
        'features': features,
        'auc_roc': round(auc, 4),
        'cv_auc_mean': round(cv_scores.mean(), 4),
        'cv_auc_std': round(cv_scores.std(), 4),
        'feature_importances': {k: round(v, 4) for k, v in importances},
        'plan_classes': le_plan.classes_.tolist(),
        'industry_classes': le_ind.classes_.tolist()
    }
    with open('model/model_metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"\n  ✓ Model saved to model/churn_model.pkl")
    print(f"  ✓ Metadata saved to model/model_metadata.json")
    print("=" * 55)
    
    return artifacts


def predict_single(artifacts, customer: dict) -> dict:
    """Predict churn probability for a single customer dict."""
    model = artifacts['model']
    le_plan = artifacts['label_encoder_plan']
    le_ind = artifacts['label_encoder_industry']
    features = artifacts['features']
    
    row = {
        'plan_enc': le_plan.transform([customer.get('plan', 'Growth')])[0],
        'industry_enc': le_ind.transform([customer.get('industry', 'SaaS')])[0],
        'usage_score': customer.get('usage_score', 50),
        'login_frequency': customer.get('login_frequency', 3),
        'support_tickets': customer.get('support_tickets', 2),
        'tenure_days': customer.get('tenure_days', 180),
        'nps_score': customer.get('nps_score', 6),
        'feature_adoption': customer.get('feature_adoption', 50)
    }
    
    X = pd.DataFrame([row])[features]
    prob = model.predict_proba(X)[0][1]
    
    if prob >= 0.65: label = 'High Risk'
    elif prob >= 0.40: label = 'Medium Risk'
    else: label = 'Low Risk'
    
    return {'churn_probability': round(prob * 100, 1), 'risk_label': label}


if __name__ == '__main__':
    import os
    os.makedirs('model', exist_ok=True)
    df = generate_data(2000)
    artifacts = train(df)
    
    # Quick test
    test_customer = {
        'plan': 'Starter', 'industry': 'SaaS',
        'usage_score': 22, 'login_frequency': 0.5,
        'support_tickets': 12, 'tenure_days': 45,
        'nps_score': 3, 'feature_adoption': 15
    }
    result = predict_single(artifacts, test_customer)
    print(f"\n  Sample prediction: {result}")
