"""
ChurnSight Analytics Backend
Flask REST API for customer churn analysis, cohort tracking, and retention metrics.
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import json
from collections import defaultdict

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
# Synthetic Data Generator
# ─────────────────────────────────────────────

def generate_customer_data(n=500, seed=42):
    """Generate realistic subscription customer data."""
    random.seed(seed)
    np.random.seed(seed)

    plans = ["Starter", "Growth", "Pro", "Enterprise"]
    plan_prices = {"Starter": 29, "Growth": 79, "Pro": 199, "Enterprise": 499}
    industries = ["SaaS", "E-commerce", "Healthcare", "Finance", "Education", "Retail", "Media"]
    churn_reasons = [
        "Price too high", "Switched to competitor", "Missing features",
        "Poor support", "No longer needed", "Budget cuts", "Technical issues"
    ]

    customers = []
    base_date = datetime(2023, 1, 1)

    for i in range(n):
        plan = random.choices(plans, weights=[35, 30, 25, 10])[0]
        industry = random.choice(industries)
        signup_month_offset = random.randint(0, 17)
        signup_date = base_date + timedelta(days=signup_month_offset * 30 + random.randint(0, 29))

        # Churn probability model
        churn_prob = 0.12
        if plan == "Starter": churn_prob += 0.15
        elif plan == "Enterprise": churn_prob -= 0.08
        usage_score = random.gauss(60, 20)
        usage_score = max(0, min(100, usage_score))
        if usage_score < 30: churn_prob += 0.20
        elif usage_score > 70: churn_prob -= 0.10
        support_tickets = random.randint(0, 15)
        if support_tickets > 8: churn_prob += 0.12
        login_freq = random.gauss(3.5, 1.5)
        login_freq = max(0.1, login_freq)
        if login_freq < 1: churn_prob += 0.18
        churn_prob = max(0.01, min(0.90, churn_prob))

        churned = random.random() < churn_prob
        tenure_days = random.randint(30, 540) if churned else random.randint(30, 600)
        churn_date = signup_date + timedelta(days=tenure_days) if churned else None
        churn_reason = random.choice(churn_reasons) if churned else None

        customers.append({
            "customer_id": f"C{10000 + i}",
            "plan": plan,
            "industry": industry,
            "mrr": plan_prices[plan],
            "signup_date": signup_date.strftime("%Y-%m-%d"),
            "churn_date": churn_date.strftime("%Y-%m-%d") if churn_date else None,
            "churned": churned,
            "tenure_days": tenure_days,
            "usage_score": round(usage_score, 1),
            "support_tickets": support_tickets,
            "login_frequency": round(login_freq, 2),
            "churn_reason": churn_reason,
            "cohort_month": signup_date.strftime("%Y-%m"),
            "health_score": round(100 - churn_prob * 100, 1)
        })

    return customers

CUSTOMERS = generate_customer_data(500)
df = pd.DataFrame(CUSTOMERS)

# ─────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "version": "1.0.0"})


@app.route("/api/overview")
def overview():
    """High-level KPI metrics."""
    total = len(df)
    churned = df["churned"].sum()
    active = total - churned
    churn_rate = round(churned / total * 100, 1)
    avg_tenure = round(df[df["churned"]]["tenure_days"].mean(), 0)
    total_mrr = df[~df["churned"]]["mrr"].sum()
    avg_ltv = round((df["mrr"] * (df["tenure_days"] / 30)).mean(), 0)

    # Monthly trend (last 12 months)
    monthly_churn = []
    base = datetime(2023, 1, 1)
    for m in range(12):
        month_str = (base + timedelta(days=m * 30)).strftime("%Y-%m")
        cohort = df[df["cohort_month"] == month_str]
        churned_m = cohort["churned"].sum()
        total_m = len(cohort)
        rate = round(churned_m / total_m * 100, 1) if total_m > 0 else 0
        monthly_churn.append({
            "month": month_str,
            "churn_rate": rate,
            "new_customers": total_m,
            "churned_customers": int(churned_m)
        })

    return jsonify({
        "total_customers": int(total),
        "active_customers": int(active),
        "churned_customers": int(churned),
        "churn_rate": churn_rate,
        "avg_tenure_days": int(avg_tenure),
        "total_mrr": int(total_mrr),
        "avg_ltv": int(avg_ltv),
        "monthly_trend": monthly_churn
    })


@app.route("/api/cohort")
def cohort():
    """Cohort retention matrix."""
    cohorts = sorted(df["cohort_month"].unique())[:12]
    matrix = []

    for cohort_month in cohorts:
        cohort_df = df[df["cohort_month"] == cohort_month]
        cohort_size = len(cohort_df)
        row = {"cohort": cohort_month, "size": cohort_size, "retention": []}

        cohort_signup = datetime.strptime(cohort_month, "%Y-%m")
        for month_offset in range(12):
            check_date = cohort_signup + timedelta(days=month_offset * 30)
            # Customers still active at this point
            still_active = cohort_df[
                (~cohort_df["churned"]) |
                (pd.to_datetime(cohort_df["churn_date"]) > check_date)
            ]
            retention_rate = round(len(still_active) / cohort_size * 100, 1) if cohort_size > 0 else 0
            row["retention"].append(retention_rate)

        matrix.append(row)

    return jsonify({"cohorts": matrix})


@app.route("/api/churn-reasons")
def churn_reasons():
    """Breakdown of why customers churn."""
    churned_df = df[df["churned"]]
    reasons = churned_df["churn_reason"].value_counts().reset_index()
    reasons.columns = ["reason", "count"]
    reasons["percentage"] = round(reasons["count"] / len(churned_df) * 100, 1)

    return jsonify({"reasons": reasons.to_dict("records")})


@app.route("/api/plan-analysis")
def plan_analysis():
    """Churn rate and metrics by subscription plan."""
    result = []
    for plan in ["Starter", "Growth", "Pro", "Enterprise"]:
        plan_df = df[df["plan"] == plan]
        churned = plan_df["churned"].sum()
        total = len(plan_df)
        result.append({
            "plan": plan,
            "total": int(total),
            "churned": int(churned),
            "churn_rate": round(churned / total * 100, 1) if total > 0 else 0,
            "avg_usage": round(plan_df["usage_score"].mean(), 1),
            "avg_tenure": round(plan_df["tenure_days"].mean(), 0),
            "mrr": int(plan_df[~plan_df["churned"]]["mrr"].sum())
        })
    return jsonify({"plans": result})


@app.route("/api/risk-segments")
def risk_segments():
    """Customer risk segmentation."""
    active_df = df[~df["churned"]].copy()

    def risk_level(row):
        score = 0
        if row["usage_score"] < 30: score += 3
        elif row["usage_score"] < 50: score += 1
        if row["login_frequency"] < 1: score += 3
        elif row["login_frequency"] < 2: score += 1
        if row["support_tickets"] > 8: score += 2
        if row["plan"] == "Starter": score += 1
        if score >= 5: return "High Risk"
        elif score >= 3: return "Medium Risk"
        else: return "Low Risk"

    active_df["risk"] = active_df.apply(risk_level, axis=1)
    risk_counts = active_df["risk"].value_counts().reset_index()
    risk_counts.columns = ["segment", "count"]
    risk_counts["mrr_at_risk"] = risk_counts.apply(
        lambda r: int(active_df[active_df["risk"] == r["segment"]]["mrr"].sum()), axis=1
    )

    return jsonify({"segments": risk_counts.to_dict("records")})


@app.route("/api/ltv-distribution")
def ltv_distribution():
    """Customer lifetime value distribution."""
    ltv_df = df.copy()
    ltv_df["ltv"] = ltv_df["mrr"] * (ltv_df["tenure_days"] / 30)

    buckets = [
        {"label": "$0–$500", "min": 0, "max": 500},
        {"label": "$500–$1K", "min": 500, "max": 1000},
        {"label": "$1K–$2K", "min": 1000, "max": 2000},
        {"label": "$2K–$5K", "min": 2000, "max": 5000},
        {"label": "$5K+", "min": 5000, "max": 999999},
    ]
    result = []
    for b in buckets:
        count = len(ltv_df[(ltv_df["ltv"] >= b["min"]) & (ltv_df["ltv"] < b["max"])])
        result.append({"bucket": b["label"], "count": int(count)})

    return jsonify({
        "distribution": result,
        "avg_ltv": round(ltv_df["ltv"].mean(), 0),
        "median_ltv": round(ltv_df["ltv"].median(), 0),
        "p90_ltv": round(ltv_df["ltv"].quantile(0.9), 0)
    })


@app.route("/api/industry-analysis")
def industry_analysis():
    """Churn rate by industry."""
    result = []
    for industry in df["industry"].unique():
        ind_df = df[df["industry"] == industry]
        churned = ind_df["churned"].sum()
        total = len(ind_df)
        result.append({
            "industry": industry,
            "total": int(total),
            "churned": int(churned),
            "churn_rate": round(churned / total * 100, 1) if total > 0 else 0,
            "avg_ltv": round((ind_df["mrr"] * ind_df["tenure_days"] / 30).mean(), 0)
        })
    result.sort(key=lambda x: x["churn_rate"], reverse=True)
    return jsonify({"industries": result})


@app.route("/api/predict", methods=["POST"])
def predict():
    """Rule-based churn risk prediction for a customer profile."""
    data = request.json
    usage = float(data.get("usage_score", 50))
    login_freq = float(data.get("login_frequency", 3))
    tickets = int(data.get("support_tickets", 2))
    plan = data.get("plan", "Growth")
    tenure = int(data.get("tenure_days", 180))

    # Score-based model
    risk_score = 0
    if usage < 30: risk_score += 35
    elif usage < 50: risk_score += 15
    elif usage > 75: risk_score -= 10

    if login_freq < 1: risk_score += 30
    elif login_freq < 2: risk_score += 12
    elif login_freq > 4: risk_score -= 8

    if tickets > 10: risk_score += 20
    elif tickets > 5: risk_score += 10

    plan_adj = {"Starter": 15, "Growth": 5, "Pro": -5, "Enterprise": -12}
    risk_score += plan_adj.get(plan, 0)

    if tenure < 90: risk_score += 10
    elif tenure > 365: risk_score -= 8

    risk_score = max(1, min(99, 20 + risk_score))

    if risk_score >= 65: label = "High Risk"
    elif risk_score >= 40: label = "Medium Risk"
    else: label = "Low Risk"

    recommendations = []
    if usage < 40: recommendations.append("Schedule a product walkthrough session")
    if login_freq < 1.5: recommendations.append("Send re-engagement email campaign")
    if tickets > 7: recommendations.append("Assign a dedicated customer success manager")
    if plan == "Starter" and tenure > 180: recommendations.append("Offer upgrade incentive to Growth plan")
    if risk_score >= 65: recommendations.append("Initiate proactive retention outreach immediately")

    return jsonify({
        "churn_probability": risk_score,
        "risk_label": label,
        "recommendations": recommendations
    })


@app.route("/api/customers")
def customers():
    """Paginated customer list with filters."""
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    plan_filter = request.args.get("plan", "")
    risk_filter = request.args.get("risk", "")

    filtered = df.copy()
    if plan_filter:
        filtered = filtered[filtered["plan"] == plan_filter]

    start = (page - 1) * per_page
    end = start + per_page
    page_data = filtered.iloc[start:end]

    return jsonify({
        "customers": page_data.fillna("").to_dict("records"),
        "total": len(filtered),
        "page": page,
        "pages": (len(filtered) + per_page - 1) // per_page
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
