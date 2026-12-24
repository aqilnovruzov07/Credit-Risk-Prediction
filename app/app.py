
import streamlit as st
import pandas as pd
import joblib
import uuid
from pathlib import Path

# PostHog analitikası
try:
    from posthog import Posthog
except ImportError:
    Posthog = None


# --------------------------------------------------
# 1. Səhifə parametrləri
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Risk Prediction")
st.write(
    "Logistic Regression modeli ilə kredit riskinin qiymətləndirilməsi."
)


# --------------------------------------------------
# 2. PostHog analitika sistemi
# --------------------------------------------------

@st.cache_resource
def create_posthog_client(project_token, host):
    return Posthog(
        project_token,
        host=host,
        disable_geoip=True,
        flush_at=1
    )


def get_analytics_client():

    if Posthog is None:
        return None

    try:
        token = st.secrets.get("POSTHOG_PROJECT_TOKEN", "")
        host = st.secrets.get(
            "POSTHOG_HOST",
            "https://us.i.posthog.com"
        )

        if not token:
            return None

        return create_posthog_client(token, host)

    except Exception:
        return None


def track_event(event_name, properties=None):

    client = get_analytics_client()

    if client is None:
        return False

    try:
        client.capture(
            event_name,
            distinct_id=st.session_state.analytics_session_id,
            properties=properties or {},
            options={"process_person_profile": False},
            disable_geoip=True
        )
        return True

    except Exception:
        return False


# Hər Streamlit sessiyası üçün təsadüfi ID
if "analytics_session_id" not in st.session_state:
    st.session_state.analytics_session_id = str(uuid.uuid4())


# Tətbiqin açılmasını bir dəfə qeydə al
if not st.session_state.get("app_opened_tracked", False):

    if track_event("app_opened", {
        "app_name": "Credit Risk Prediction"
    }):
        st.session_state.app_opened_tracked = True


# --------------------------------------------------
# 3. Modelin yüklənməsi
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "credit_risk_logistic.pkl"


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact["model"], artifact["threshold"]


try:
    model, threshold = load_model()

except FileNotFoundError:
    st.error(
        "Model faylı tapılmadı. "
        "credit_risk_logistic.pkl faylını models qovluğuna yerləşdir."
    )
    st.stop()

except Exception as e:
    st.error(f"Model yüklənərkən xəta baş verdi: {e}")
    st.stop()


# --------------------------------------------------
# 4. İstifadəçi məlumatları
# --------------------------------------------------

st.subheader("Kredit məlumatlarını daxil edin")

with st.form("credit_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Yaş",
            min_value=18,
            max_value=100,
            value=25
        )

        income = st.number_input(
            "İllik gəlir (AZN)",
            min_value=1,
            value=30000
        )

        home = st.selectbox(
            "Yaşayış vəziyyəti",
            ["RENT", "OWN", "MORTGAGE", "OTHER"]
        )

        emp_length = st.number_input(
            "İş təcrübəsi (il)",
            min_value=0.0,
            max_value=60.0,
            value=3.0,
            step=0.5
        )

        credit_history = st.number_input(
            "Kredit tarixçəsi (il)",
            min_value=0.0,
            max_value=50.0,
            value=3.0
        )

    with col2:

        intent = st.selectbox(
            "Kredit məqsədi",
            [
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
                "VENTURE",
                "HOMEIMPROVEMENT",
                "DEBTCONSOLIDATION"
            ]
        )

        grade = st.selectbox(
            "Kredit dərəcəsi",
            ["A", "B", "C", "D", "E", "F", "G"]
        )

        loan_amount = st.number_input(
            "Kredit məbləği (AZN)",
            min_value=1,
            value=5000
        )

        interest_rate = st.number_input(
            "Faiz dərəcəsi (%)",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=0.1
        )

        previous_default = st.selectbox(
            "Əvvəlki kredit üzrə gecikmə/default",
            ["N", "Y"]
        )

    submitted = st.form_submit_button(
        "Kredit riskini hesabla",
        use_container_width=True
    )


# --------------------------------------------------
# 5. Proqnoz
# --------------------------------------------------

if submitted:

    loan_percent_income = loan_amount / income

    input_data = pd.DataFrame([{
        "person_age": age,
        "person_income": income,
        "person_home_ownership": home,
        "person_emp_length": emp_length,
        "loan_intent": intent,
        "loan_grade": grade,
        "loan_amnt": loan_amount,
        "loan_int_rate": interest_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": previous_default,
        "cb_person_cred_hist_length": credit_history
    }])

    try:

        probability = model.predict_proba(input_data)[0][1]
        prediction = int(probability >= threshold)

        # Analitika üçün yalnız risk kateqoriyasını göndəririk.
        # Kredit məlumatları və ehtimal faizi göndərilmir.
        risk_category = (
            "high_risk" if prediction == 1 else "low_risk"
        )

        track_event(
            "prediction_completed",
            {
                "risk_category": risk_category
            }
        )

        st.divider()
        st.subheader("Analiz nəticəsi")

        st.metric(
            "Default ehtimalı",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:

            st.error(
                "⚠️ Yüksək risk: Model default ehtimalını "
                "yüksək qiymətləndirir."
            )

        else:

            st.success(
                "✅ Aşağı risk: Model default ehtimalını "
                "nisbətən aşağı qiymətləndirir."
            )

        st.write(
            f"Modelin qərar həddi: **{threshold}**"
        )

        st.caption(
            "Bu nəticə tədris və nümayiş məqsədlidir. "
            "Real kredit qərarlarında təkbaşına istifadə edilməməlidir."
        )

    except Exception as e:

        st.error(f"Proqnoz zamanı xəta baş verdi: {e}")


# --------------------------------------------------
# 6. Məxfilik haqqında məlumat
# --------------------------------------------------

st.divider()

st.caption(
    "Analitika məqsədilə təsadüfi sessiya ID-si və proqnozun "
    "risk kateqoriyası qeydə alınır. Daxil edilən kredit məlumatları "
    "analitika sisteminə göndərilmir."
)
