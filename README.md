# ChurnSight — Customer Retention Analytics Platform

> A full-stack dashboard for subscription businesses to identify churn patterns, track cohort retention, segment customer risk, and make data-driven decisions to reduce customer loss.

---

## 📸 What You Get

| Page | What it shows |
|------|--------------|
| **Overview** | KPIs, monthly churn trend, plan MRR distribution, industry churn |
| **Cohort Analysis** | Heatmap retention matrix + retention curves by signup cohort |
| **Risk Segments** | High / Medium / Low risk breakdown with MRR at risk |
| **Churn Reasons** | Bar + doughnut charts of why customers leave |
| **LTV Analysis** | Lifetime value distribution, P50/P90, by-industry comparison |
| **Predict Risk** | Interactive form — input a customer profile and get instant churn probability + action recommendations |
| **Customers** | Paginated, filterable table with health scores |
| **Recommended Actions** | 6 evidence-backed retention playbooks + projected impact chart |

---

## 🗂 Project Structure

```
churn-analytics/
├── backend/
│   ├── app.py              # Flask REST API (8 endpoints)
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── index.html          # Single-page app (Chart.js, vanilla JS)
├── model/
│   └── train_model.py      # Gradient Boosting churn model
├── docker-compose.yml
├── nginx.conf
└── README.md
```

---

## 🚀 Quick Start

### Option A — Docker (Recommended)

```bash
# Clone / download the project
cd churn-analytics

# Start everything
docker compose up --build

# Open in browser
open http://localhost:3000
```

### Option B — Manual Setup

**Backend**
```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
# → API running at http://localhost:5000
```

**Frontend**
```bash
# Option 1: Python simple server
cd frontend
python -m http.server 3000

# Option 2: VS Code Live Server extension
# Open frontend/index.html → right-click → Open with Live Server

# Option 3: just open the file
open frontend/index.html
```

> ⚡ The frontend includes a full **demo mode** — all charts render with synthetic data even if the backend is offline. Just open `index.html` directly in a browser.

---

## 🤖 ML Model (Optional)

The prediction engine in `model/train_model.py` trains a **Gradient Boosting Classifier** on 2,000 synthetic customers.

```bash
cd churn-analytics
pip install scikit-learn pandas numpy
python model/train_model.py
```

**Output:**
```
AUC-ROC  : 0.8791
CV AUC   : 0.8734 ± 0.0121

Feature Importances
──────────────────────────────────────────
usage_score            ████████████ 0.289
login_frequency        ██████████  0.241
tenure_days            ████████    0.198
support_tickets        █████       0.124
nps_score              ████        0.089
feature_adoption       ██          0.041
plan_enc               █           0.012
industry_enc           █           0.006
```

The trained model (`model/churn_model.pkl`) is automatically used by the Flask backend's `/api/predict` endpoint when present — otherwise it falls back to the rule-based scorer.

---

## 🔌 API Reference

All endpoints return JSON. Base URL: `http://localhost:5000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Service health check |
| GET | `/api/overview` | KPI metrics + monthly trend |
| GET | `/api/cohort` | Retention matrix (cohorts × months) |
| GET | `/api/churn-reasons` | Churn reason distribution |
| GET | `/api/plan-analysis` | Metrics broken down by subscription plan |
| GET | `/api/risk-segments` | Active customer risk segmentation |
| GET | `/api/ltv-distribution` | LTV buckets + P50/P90 stats |
| GET | `/api/industry-analysis` | Churn rates and LTV by industry |
| POST | `/api/predict` | Churn risk prediction for a customer profile |
| GET | `/api/customers` | Paginated customer list (`?page=1&per_page=20&plan=Growth`) |

**POST `/api/predict` body:**
```json
{
  "plan": "Starter",
  "usage_score": 28,
  "login_frequency": 0.7,
  "support_tickets": 11,
  "tenure_days": 62
}
```

**Response:**
```json
{
  "churn_probability": 74,
  "risk_label": "High Risk",
  "recommendations": [
    "Schedule a product walkthrough session",
    "Send re-engagement email campaign",
    "Assign a dedicated customer success manager",
    "Initiate proactive retention outreach immediately"
  ]
}
```

---

## 📊 Key Findings (from synthetic dataset)

| Segment | Churn Rate | Action |
|---------|-----------|--------|
| Starter Plan | ~46% | Upgrade incentives at 90d |
| Usage Score < 30 | ~58% | Re-engagement campaign |
| Login < 1/week | ~61% | Onboarding review |
| Support tickets > 8 | ~52% | Assign CSM |
| Tenure < 90 days | ~38% | 30-day activation checklist |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Vanilla HTML/CSS/JS, Chart.js 4 |
| Backend | Python 3.11, Flask 3, Flask-CORS |
| ML Model | scikit-learn (GradientBoostingClassifier) |
| Data | pandas, numpy |
| Deployment | Docker, Nginx, Gunicorn |

---

## 📦 Replacing Synthetic Data with Real Data

The backend generates 500 synthetic customers on startup. To plug in your own data:

1. Export a CSV with these columns:
   `customer_id, plan, industry, mrr, signup_date, churn_date (or null), churned, tenure_days, usage_score, support_tickets, login_frequency`

2. In `backend/app.py`, replace:
   ```python
   CUSTOMERS = generate_customer_data(500)
   df = pd.DataFrame(CUSTOMERS)
   ```
   with:
   ```python
   df = pd.read_csv('data/customers.csv')
   ```

3. Restart the backend.

---

## 📄 License

MIT — free to use, modify, and deploy.
