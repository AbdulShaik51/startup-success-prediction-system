import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from groq import Groq
from dotenv import load_dotenv
import os
load_dotenv()
st.set_page_config(page_title="Startup Success Prediction", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/pipeline.joblib")
    print(model)
    with open("models/feature_columns.json", "r") as f:
        feature_columns = json.load(f)
    with open("models/medians.json", "r") as f:
        medians = json.load(f)
    with open("models/category_options.json", "r") as f:
        category_options = json.load(f)

    coef_df = pd.read_csv("models/coef_importance.csv")
    return model, feature_columns, medians, category_options, coef_df

model, FEATURE_COLUMNS, MEDIANS, CATEGORY_OPTIONS, COEF_DF = load_artifacts()


# ---- Custom CSS ----
st.markdown("""
<style>
.title-box {
    background: linear-gradient(135deg, #667eea, green);
    padding: 10px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0px 8px 25px rgba(0,0,0,0.15);
    margin-bottom: 25px;
}

.title-box h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
    letter-spacing: 1px;
    margin: 0;
}

.title-box p {
    color: #f1f1f1;
    font-size: 18px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---- Title Container ----
st.markdown("""
<div class="title-box">
    <h1>🚀 Startup Success Prediction</h1>
    <p>AI-powered insights to predict startup growth & success</p>
</div>
""", unsafe_allow_html=True)
funding_usd=0
funding_rounds=0
founded_year=0
time_to_first_funding_days=0
leave_time_blank=0
leave_founded_blank=0
category=None
score=0
tab1, tab2, tab3 = st.tabs(["Success Prediction", "Feature Engineering", "AI Analysis"])

# -----------------------------
# TAB 1 — Predictor
# -----------------------------
with tab1:
    with st.container(border=True):
        st.error("This application predicts the probability of a startup's success using early-stage signals: funding, funding rounds, category and simple location flags")
        col1, col2, col3 = st.columns(3)

        with col1:
            funding_usd = st.number_input("Total funding (USD)", min_value=0.0, value=5_000_000.0, step=100_000.0)
            funding_rounds = st.number_input("Funding rounds", min_value=1, value=2, step=1)

        with col2:
            founded_year = st.number_input("Founded year (optional)", min_value=1900, max_value=2030, value=2016, step=1)
            time_to_first_funding_days = st.number_input("Days to first funding (optional)", min_value=0, value=550, step=10)

        with col3:
            is_germany = True
            is_berlin = True
            leave_time_blank = st.checkbox("I don't know days to first funding", value=False)
            leave_founded_blank = st.checkbox("I don't know founded year", value=False)
            category = st.selectbox("Primary category", CATEGORY_OPTIONS)
        # col1, col2, col3 = st.columns(3)
        # tech_stack = [ "Python", "Java", "C", "C++", "C#", "JavaScript",'AI' ,"TypeScript", "Go", "Rust", "R", "PHP", "Kotlin", "Swift", "Scala", "Dart", "Django", "Flask", "FastAPI", "Spring Boot", "Node.js", "Express.js", "NestJS", ".NET Core", "Laravel", "Ruby on Rails", "React", "Angular", "Vue.js", "Next.js", "Svelte", "Streamlit", "Flutter", "React Native", "MySQL", "PostgreSQL", "MongoDB", "SQLite", "Oracle", "SQL Server", "Firebase", "Redis", "Cassandra", "TensorFlow", "PyTorch", "Scikit-learn", "Keras", "XGBoost", "LightGBM", "OpenCV", "NLP", "Transformers", "AWS", "Azure", "Google Cloud", "Docker", "Kubernetes", "Jenkins", "GitHub Actions", "Terraform", "HTML", "CSS", "Bootstrap", "Tailwind CSS", "Material UI", "Sass", "Apache Kafka", "Apache Spark", "Hadoop", "Airflow" ]
        # emp=col1.number_input('Number of Employees',value=100)
        # rev=col2.number_input('Annual Revenue ($M)',value=300)
        # tech=col3.multiselect('Tech Stack',tech_stack)
        # Build a single-row dataframe with EXACT expected columns
        row = {c: 0 for c in FEATURE_COLUMNS}

        # Handle founded_year + missing flag
        if leave_founded_blank:
            row["founded_year_missing"] = 1
            row["founded_year"] = MEDIANS["founded_year"]
        else:
            row["founded_year_missing"] = 0
            row["founded_year"] = float(founded_year)

        # Handle time_to_first_funding_days + missing flag
        if leave_time_blank:
            row["first_funding_missing"] = 1
            row["time_to_first_funding_days"] = MEDIANS["time_to_first_funding_days"]
            row["time_to_first_funding_days_log"] = MEDIANS["time_to_first_funding_days_log"]
        else:
            row["first_funding_missing"] = 0
            row["time_to_first_funding_days"] = float(time_to_first_funding_days)
            row["time_to_first_funding_days_log"] = float(np.log1p(time_to_first_funding_days))

        # Funding fields (we assume user knows these)
        row["funding_missing"] = 0
        row["funding_total_usd_log"] = float(np.log1p(funding_usd))
        row["funding_rounds_log"] = float(np.log1p(funding_rounds))

        # Location flags
        row["is_germany"] = int(is_germany)
        row["is_berlin"] = int(is_berlin and is_germany)  # keep consistent

        # Category unknown flag + one-hot encoding
        row["category_unknown"] = int(category == "Unknown")

        # pd.get_dummies(drop_first=True) baseline category has no dummy column
        # For all other categories, set the corresponding dummy column = 1 if it exists in features
        if category != "Biotechnology":  # baseline (adjust if you used a different baseline)
            cat_col = f"category_simplified_{category}"
            if cat_col in row:
                row[cat_col] = 1

        X_input = pd.DataFrame([row], columns=FEATURE_COLUMNS)

        col1, col2, col3 = st.columns([2, 2, 1])

        if col2.button("🚀 Predict Success Probability", type="primary"):

            proba = model.predict_proba(X_input)[:, 1][0]   # example: 0.002 → 0.20%
            proba_percent = proba * 100
            score=proba_percent
            st.markdown(' ')
            col1,col2=st.columns(2)

            # ---------- COL 1 : SCORE ANALYSIS ----------
            with col1:
                st.markdown("### 📊 Success Score Analysis")

                st.metric(
                    label="Predicted Probability of Success",
                    value=f"{proba_percent:.2f}%",
                    delta="Low Chance" if proba < 0.3 else "High Potential",
                    delta_color="inverse"
                )

                st.progress(proba)

                if proba < 0.3:
                    st.error("⚠️ Low probability: startup needs strong improvements")
                elif proba < 0.6:
                    st.warning("🟡 Moderate probability: some risk involved")
                else:
                    st.success("✅ High probability: strong startup fundamentals")

            # ---------- COL 2 : GRAPH ----------
            with col2:
                st.markdown("### 📈 Probability Visualization")
                fig, ax = plt.subplots()

                labels = ["Failure", "Success"]
                values = [1 - proba, proba]
                colors = ["#e74c3c", "#2ecc71"]   # red, green

                bars = ax.bar(labels, values, color=colors)

                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")

                # Add percentage labels
                for bar, value in zip(bars, values):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 0.02,
                        f"{value * 100:.2f}%",
                        ha="center",
                        fontweight="bold"
                    )

                st.pyplot(fig)



# -----------------------------
# TAB 2 — Model & Features
# -----------------------------
with tab2:
    st.subheader("Top 10 Feature Effects (absolute coefficient size)")

    topn = COEF_DF.head(10).copy()
    fig, ax = plt.subplots()
    ax.barh(topn["feature"][::-1], topn["abs_coef"][::-1])
    ax.set_xlabel("Absolute Coefficient")
    ax.set_ylabel("Feature")
    st.pyplot(fig)
with tab3:
    client = Groq(
        api_key=os.getenv("GROQ_API_KEY")  # store safely in Streamlit secrets
        )
    def groq_reasoning(
            funding_rounds,
            category,
            founded_year,
            time_to_first_funding_days,
            score
        ):
        prompt = f"""
            You are a startup growth and venture capital expert.

            Startup Details:
            - Funding Rounds: {funding_rounds}
            - Category: {category}
            - Founded Year: {founded_year}
            - Time to First Funding (days): {time_to_first_funding_days}
            - Predicted Success Score: {score:.2f}

            TASK:
            1. If the success score is HIGH (> 0.6):
            - Explain why the startup has strong potential
            - Suggest advanced strategies to further enhance productivity, scalability, and market leadership

            2. If the success score is LOW (< 0.4):
            - Explain the possible reasons for low success probability
            - Clearly list key factors that need improvement
            - Provide actionable steps to improve startup success

            3. If score is MODERATE:
            - Give balanced feedback with risks and opportunities

            Use bullet points.
            Keep the explanation practical, business-focused, and easy to understand.
            Avoid generic advice.
            Don't give any markdown an ** and all.
            Don't give any Introduction and conclusions and all information.
            """

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
            max_tokens=500
        )

        return response.choices[0].message.content
    score_analysis = groq_reasoning(
        funding_rounds=funding_rounds,
        category=category,
        founded_year=founded_year,
        time_to_first_funding_days=time_to_first_funding_days,
        score=score
    )

    st.markdown("## 🤖 AI Startup Advisor Insights")
    st.info(score_analysis)