import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

from security import (
    validate_age,
    validate_numeric,
    validate_binary,
    validate_sex,
    validate_referral_source,
    sanitize_text,
    verify_model_integrity
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

HASH_FILE = os.path.join(
    MODEL_DIR,
    "model_hashes.json"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Thyroid Disease Prediction",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# FEATURE INFORMATION
# ============================================================

categorical_columns = [
    "sex",
    "on_thyroxine",
    "query_on_thyroxine",
    "on_antithyroid_meds",
    "sick",
    "pregnant",
    "thyroid_surgery",
    "I131_treatment",
    "query_hypothyroid",
    "query_hyperthyroid",
    "lithium",
    "goitre",
    "tumor",
    "hypopituitary",
    "psych",
    "TSH_measured",
    "T3_measured",
    "TT4_measured",
    "T4U_measured",
    "FTI_measured",
    "TBG_measured",
    "referral_source"
]


feature_order = [
    "age",
    "sex",
    "on_thyroxine",
    "query_on_thyroxine",
    "on_antithyroid_meds",
    "sick",
    "pregnant",
    "thyroid_surgery",
    "I131_treatment",
    "query_hypothyroid",
    "query_hyperthyroid",
    "lithium",
    "goitre",
    "tumor",
    "hypopituitary",
    "psych",
    "TSH_measured",
    "TSH",
    "T3_measured",
    "T3",
    "TT4_measured",
    "TT4",
    "T4U_measured",
    "T4U",
    "FTI_measured",
    "FTI",
    "TBG_measured",
    "referral_source"
]


# ============================================================
# LOAD MODELS WITH SHA-256 INTEGRITY CHECK
# ============================================================

@st.cache_resource
def load_models():

    # --------------------------------------------------------
    # VERIFY MODEL INTEGRITY
    # --------------------------------------------------------

    integrity_ok, integrity_message = verify_model_integrity(
        MODEL_DIR,
        HASH_FILE
    )

    if not integrity_ok:
        raise RuntimeError(
            integrity_message
        )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    xgb_model = joblib.load(
        os.path.join(
            MODEL_DIR,
            "xgboost_tuned.pkl"
        )
    )

    catboost_model = joblib.load(
        os.path.join(
            MODEL_DIR,
            "catboost_tuned.pkl"
        )
    )

    lightgbm_model = joblib.load(
        os.path.join(
            MODEL_DIR,
            "lightgbm_tuned.pkl"
        )
    )

    # --------------------------------------------------------
    # LOAD PREPROCESSING OBJECTS
    # --------------------------------------------------------

    label_encoder = joblib.load(
        os.path.join(
            MODEL_DIR,
            "label_encoder.pkl"
        )
    )

    ordinal_encoder = joblib.load(
        os.path.join(
            MODEL_DIR,
            "ordinal_encoder.pkl"
        )
    )

    return (
        xgb_model,
        catboost_model,
        lightgbm_model,
        label_encoder,
        ordinal_encoder
    )


# ============================================================
# HEADER
# ============================================================

st.title(
    "🩺 Thyroid Disease Prediction System"
)

st.write(
    "An Intelligent Explainable Ensemble Machine Learning "
    "Framework for Multi-Class Thyroid Disease Prediction"
)

st.info(
    "Enter the patient's information and thyroid test values "
    "to generate an AI-based prediction."
)


# ============================================================
# LOAD MODELS
# ============================================================

try:

    (
        xgb_model,
        catboost_model,
        lightgbm_model,
        label_encoder,
        ordinal_encoder
    ) = load_models()

    st.success(
        "🔐 Model integrity verified successfully. "
        "All trained models are ready."
    )

except Exception as error:

    st.error(
        "🚨 Model security verification failed."
    )

    st.error(
        str(error)
    )

    st.stop()


# ============================================================
# PATIENT INFORMATION
# ============================================================

st.header(
    "👤 Patient Information"
)

col1, col2, col3 = st.columns(3)


with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=None,
        placeholder="Enter age",
        step=1
    )


with col2:

    sex = st.selectbox(
        "Sex",
        [
            "-- Select --",
            "F",
            "M"
        ]
    )


with col3:

    referral_source = st.selectbox(
        "Referral Source",
        [
            "-- Select --",
            "STMW",
            "SVHC",
            "SVHD",
            "SVI",
            "WEST",
            "other"
        ]
    )


# ============================================================
# MEDICAL / HISTORY FEATURES
# ============================================================

st.header(
    "🏥 Medical & History Information"
)

st.write(
    "Select the appropriate option for each condition."
)


binary_options = {

    "on_thyroxine":
        "On Thyroxine",

    "query_on_thyroxine":
        "Query on Thyroxine",

    "on_antithyroid_meds":
        "On Antithyroid Medication",

    "sick":
        "Sick",

    "pregnant":
        "Pregnant",

    "thyroid_surgery":
        "Thyroid Surgery",

    "I131_treatment":
        "I131 Treatment",

    "query_hypothyroid":
        "Query Hypothyroidism",

    "query_hyperthyroid":
        "Query Hyperthyroidism",

    "lithium":
        "Lithium",

    "goitre":
        "Goitre",

    "tumor":
        "Tumor",

    "hypopituitary":
        "Hypopituitary",

    "psych":
        "Psychological Condition"
}


binary_values = {}

columns = st.columns(3)


for index, (feature, label) in enumerate(
    binary_options.items()
):

    with columns[index % 3]:

        binary_values[feature] = st.selectbox(
            label,
            [
                "-- Select --",
                "f",
                "t"
            ],
            key=feature
        )


# ============================================================
# THYROID TEST AVAILABILITY
# ============================================================

st.header(
    "🧪 Thyroid Test Availability"
)

st.write(
    "Select whether each thyroid test is available."
)


measurement_features = {

    "TSH_measured":
        "TSH Measured",

    "T3_measured":
        "T3 Measured",

    "TT4_measured":
        "TT4 Measured",

    "T4U_measured":
        "T4U Measured",

    "FTI_measured":
        "FTI Measured",

    "TBG_measured":
        "TBG Measured"
}


measurement_values = {}

columns = st.columns(3)


for index, (feature, label) in enumerate(
    measurement_features.items()
):

    with columns[index % 3]:

        measurement_values[feature] = st.selectbox(
            label,
            [
                "-- Select --",
                "f",
                "t"
            ],
            key=feature
        )


# ============================================================
# THYROID TEST VALUES
# ============================================================

st.header(
    "🔬 Thyroid Test Values"
)

st.write(
    "Enter the available thyroid laboratory test values."
)


col1, col2, col3 = st.columns(3)


with col1:

    TSH = st.number_input(
        "TSH",
        min_value=0.0,
        value=None,
        placeholder="Enter TSH",
        max_value=10.0,
        step=0.1
    )
    T3 = st.number_input(
        "T3",
        min_value=0.0,
        value=None,
        placeholder="Enter T3",
        step=0.1
    )


with col2:

    TT4 = st.number_input(
        "TT4",
        min_value=0.0,
        max_value=500.0,       value=None,
        placeholder="Enter TT4",
        step=1.0
    )

    T4U = st.number_input(
        "T4U",
        min_value=0.0,
        value=None,
        placeholder="Enter T4U",
        step=0.01
    )


with col3:

    FTI = st.number_input(
        "FTI",
        min_value=0.0,
        value=None,
        placeholder="Enter FTI",
        step=1.0
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.divider()

predict_button = st.button(
    "🔍 Predict Thyroid Condition",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # ========================================================
    # CHECK MISSING INPUTS
    # ========================================================

    missing_fields = []

    if age is None:
        missing_fields.append("Age")

    if sex == "-- Select --":
        missing_fields.append("Sex")

    if referral_source == "-- Select --":
        missing_fields.append(
            "Referral Source"
        )

    for feature, label in binary_options.items():

        if binary_values[feature] == "-- Select --":
            missing_fields.append(label)

    for feature, label in measurement_features.items():

        if measurement_values[feature] == "-- Select --":
            missing_fields.append(label)

    if TSH is None:
        missing_fields.append("TSH")

    if T3 is None:
        missing_fields.append("T3")

    if TT4 is None:
        missing_fields.append("TT4")

    if T4U is None:
        missing_fields.append("T4U")

    if FTI is None:
        missing_fields.append("FTI")


    # ========================================================
    # STOP IF MISSING
    # ========================================================

    if missing_fields:

        st.error(
            "⚠️ Please complete all required fields "
            "before prediction."
        )

        st.write(
            "Missing fields:"
        )

        for field in missing_fields:

            st.write(
                f"• {field}"
            )

        st.stop()


    # ========================================================
    # SECURITY VALIDATION
    # ========================================================

    st.subheader(
        "🔐 Security Validation"
    )

    try:

        # ----------------------------------------------------
        # AGE
        # ----------------------------------------------------

        valid, message = validate_age(
            age
        )

        if not valid:
            raise ValueError(message)

        st.write(
            "✓ Age validation passed"
        )


        # ----------------------------------------------------
        # SEX
        # ----------------------------------------------------

        clean_sex = sanitize_text(
            sex
        ).upper()

        valid, message = validate_sex(
            clean_sex
        )

        if not valid:
            raise ValueError(message)

        st.write(
            "✓ Sex validation passed"
        )


        # ----------------------------------------------------
        # BINARY FEATURES
        # ----------------------------------------------------

        clean_binary_values = {}

        for feature in binary_options:

            clean_value = sanitize_text(
                binary_values[feature]
            ).lower()

            valid, message = validate_binary(
                clean_value,
                feature
            )

            if not valid:
                raise ValueError(message)

            clean_binary_values[
                feature
            ] = clean_value


        # ----------------------------------------------------
        # MEASUREMENT FEATURES
        # ----------------------------------------------------

        clean_measurement_values = {}

        for feature in measurement_features:

            clean_value = sanitize_text(
                measurement_values[feature]
            ).lower()

            valid, message = validate_binary(
                clean_value,
                feature
            )

            if not valid:
                raise ValueError(message)

            clean_measurement_values[
                feature
            ] = clean_value


        st.write(
            "✓ Binary input validation passed"
        )


        # ----------------------------------------------------
        # REFERRAL SOURCE
        # ----------------------------------------------------

        clean_referral = sanitize_text(
            referral_source
        )

        referral_index = categorical_columns.index(
            "referral_source"
        )

        valid_sources = list(
            ordinal_encoder.categories_[
                referral_index
            ]
        )

        valid, message = validate_referral_source(
            clean_referral,
            valid_sources
        )

        if not valid:
            raise ValueError(message)

        st.write(
            "✓ Referral source validation passed"
        )


        # ----------------------------------------------------
        # NUMERICAL VALUES
        # ----------------------------------------------------

        numeric_fields = {

            "TSH": TSH,

            "T3": T3,

            "TT4": TT4,

            "T4U": T4U,

            "FTI": FTI
        }


        for field_name, field_value in (
            numeric_fields.items()
        ):

            valid, message = validate_numeric(
                field_value,
                field_name,
                0,
                100000
            )

            if not valid:
                raise ValueError(message)


        st.write(
            "✓ Numerical input validation passed"
        )

        st.success(
            "✓ All patient inputs passed security checks"
        )


    except Exception as error:

        st.error(
            f"🚨 Security validation failed: {error}"
        )

        st.stop()


    # ========================================================
    # CREATE PATIENT DATA
    # ========================================================

    patient_data = {

        "age":
            age,

        "sex":
            clean_sex,

        "on_thyroxine":
            clean_binary_values["on_thyroxine"],

        "query_on_thyroxine":
            clean_binary_values["query_on_thyroxine"],

        "on_antithyroid_meds":
            clean_binary_values["on_antithyroid_meds"],

        "sick":
            clean_binary_values["sick"],

        "pregnant":
            clean_binary_values["pregnant"],

        "thyroid_surgery":
            clean_binary_values["thyroid_surgery"],

        "I131_treatment":
            clean_binary_values["I131_treatment"],

        "query_hypothyroid":
            clean_binary_values["query_hypothyroid"],

        "query_hyperthyroid":
            clean_binary_values["query_hyperthyroid"],

        "lithium":
            clean_binary_values["lithium"],

        "goitre":
            clean_binary_values["goitre"],

        "tumor":
            clean_binary_values["tumor"],

        "hypopituitary":
            clean_binary_values["hypopituitary"],

        "psych":
            clean_binary_values["psych"],

        "TSH_measured":
            clean_measurement_values["TSH_measured"],

        "TSH":
            TSH,

        "T3_measured":
            clean_measurement_values["T3_measured"],

        "T3":
            T3,

        "TT4_measured":
            clean_measurement_values["TT4_measured"],

        "TT4":
            TT4,

        "T4U_measured":
            clean_measurement_values["T4U_measured"],

        "T4U":
            T4U,

        "FTI_measured":
            clean_measurement_values["FTI_measured"],

        "FTI":
            FTI,

        "TBG_measured":
            clean_measurement_values["TBG_measured"],

        "referral_source":
            clean_referral
    }


    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    input_df = pd.DataFrame(
        [patient_data]
    )

    input_df = input_df[
        feature_order
    ]


    # ========================================================
    # PREPROCESSING
    # ========================================================

    st.subheader(
        "⚙️ Preprocessing"
    )

    try:

        # ----------------------------------------------------
        # ORDINAL ENCODING
        # ----------------------------------------------------

        input_df[
            categorical_columns
        ] = ordinal_encoder.transform(
            input_df[
                categorical_columns
            ]
        )

        st.write(
            "✓ Categorical encoding completed"
        )


        # ----------------------------------------------------
        # IMPORTANT:
        # NO FEATURE SCALING
        # ----------------------------------------------------
        #
        # The final evaluation pipeline uses the encoded
        # test data directly.
        #
        # Therefore Streamlit must use the same representation.
        #

        input_model = input_df[
            feature_order
        ].copy()

        st.write(
            "✓ Feature preprocessing completed"
        )


    except Exception as error:

        st.error(
            "Preprocessing failed."
        )

        st.error(
            str(error)
        )

        st.stop()


    # ========================================================
    # ENSEMBLE PREDICTION
    # ========================================================

    st.subheader(
        "🤖 Ensemble Prediction"
    )

    try:

        # ----------------------------------------------------
        # MODEL PREDICTIONS
        # ----------------------------------------------------

        xgb_prob = xgb_model.predict_proba(
            input_model
        )

        cat_prob = catboost_model.predict_proba(
            input_model
        )

        lgb_prob = lightgbm_model.predict_proba(
            input_model
        )


        # ----------------------------------------------------
        # SOFT VOTING
        # ----------------------------------------------------

        final_probabilities = (
            xgb_prob +
            cat_prob +
            lgb_prob
        ) / 3


        # ----------------------------------------------------
        # PREDICTED CLASS
        # ----------------------------------------------------

        predicted_class = np.argmax(
            final_probabilities,
            axis=1
        )[0]


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence = (
            np.max(
                final_probabilities
            ) * 100
        )


        # ----------------------------------------------------
        # RISK LEVEL
        # ----------------------------------------------------

        if confidence >= 80:

            risk_level = "Low"

        elif confidence >= 60:

            risk_level = "Moderate"

        else:

            risk_level = "High"


        # ----------------------------------------------------
        # DECODE CLASS
        # ----------------------------------------------------

        predicted_disease = (
            label_encoder.inverse_transform(
                [predicted_class]
            )[0]
        )


    except Exception as error:

        st.error(
            "Prediction failed."
        )

        st.error(
            str(error)
        )

        st.stop()


    # ========================================================
    # FINAL RESULT
    # ========================================================

    st.divider()

    st.header(
        "🎯 Prediction Result"
    )

    result_col1, result_col2, result_col3 = (
        st.columns(3)
    )


    with result_col1:

        st.metric(
            "Predicted Thyroid Class",
            predicted_disease
        )


    with result_col2:

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )


    with result_col3:

        st.metric(
            "Model-Based Risk Level",
            risk_level
        )


    # ========================================================
    # MODEL PROBABILITIES
    # ========================================================

    st.subheader(
        "📊 Individual Model Probabilities"
    )


    probability_df = pd.DataFrame({

        "Class":
            label_encoder.classes_,

        "XGBoost":
            xgb_prob[0] * 100,

        "CatBoost":
            cat_prob[0] * 100,

        "LightGBM":
            lgb_prob[0] * 100,

        "Ensemble":
            final_probabilities[0] * 100
    })


    probability_df = probability_df.round(
        2
    )


    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # ENSEMBLE PROBABILITY CHART
    # ========================================================

    st.subheader(
        "📈 Ensemble Probability Distribution"
    )


    chart_df = pd.DataFrame({

        "Class":
            label_encoder.classes_,

        "Probability":
            final_probabilities[0] * 100

    })


    st.bar_chart(
        chart_df.set_index("Class")
    )


    # ========================================================
    # SHAP ANALYSIS
    # ========================================================

    st.divider()

    st.header(
        "🧠 Explainable AI - SHAP Analysis"
    )

    st.write(
        "SHAP is used to explain which patient features "
        "contributed most to the ensemble prediction."
    )


    # ========================================================
    # SHAP BACKGROUND
    # ========================================================

    @st.cache_data
    def prepare_shap_background():

        training_file = os.path.join(
            BASE_DIR,
            "data",
            "processed",
            "X_train_original.csv"
        )


        training_data = pd.read_csv(
            training_file
        )


        training_data = training_data[
            feature_order
        ].copy()


        # ----------------------------------------------------
        # CLEAN CATEGORICAL FEATURES
        # ----------------------------------------------------

        for column in categorical_columns:

            training_data[column] = (
                training_data[column]
                .astype(str)
                .str.strip()
            )


        # ----------------------------------------------------
        # ORDINAL ENCODING
        # ----------------------------------------------------

        training_data[
            categorical_columns
        ] = ordinal_encoder.transform(
            training_data[
                categorical_columns
            ]
        )


        # ----------------------------------------------------
        # NUMERICAL CONVERSION
        # ----------------------------------------------------

        numerical_columns = [

            column
            for column in feature_order
            if column not in categorical_columns
        ]


        for column in numerical_columns:

            training_data[column] = pd.to_numeric(
                training_data[column],
                errors="coerce"
            )


        # ----------------------------------------------------
        # HANDLE MISSING NUMERICAL VALUES
        # ----------------------------------------------------

        training_data[
            numerical_columns
        ] = (
            training_data[
                numerical_columns
            ]
            .fillna(
                training_data[
                    numerical_columns
                ].median()
            )
        )


        # ----------------------------------------------------
        # IMPORTANT:
        # NO SCALING FOR SHAP
        # ----------------------------------------------------

        background = training_data[
            feature_order
        ].head(50).copy()


        return background


    # ========================================================
    # ENSEMBLE FUNCTION FOR SHAP
    # ========================================================

    def ensemble_predict_proba(X):

        # Convert NumPy input back into a DataFrame
        # so the models receive the correct feature names.

        X = np.asarray(X)

        X_df = pd.DataFrame(
            X,
            columns=feature_order
        )


        xgb_probability = (
            xgb_model.predict_proba(
                X_df
            )
        )


        cat_probability = (
            catboost_model.predict_proba(
                X_df
            )
        )


        lgb_probability = (
            lightgbm_model.predict_proba(
                X_df
            )
        )


        ensemble_probability = (
            xgb_probability +
            cat_probability +
            lgb_probability
        ) / 3


        return ensemble_probability


    # ========================================================
    # CALCULATE SHAP
    # ========================================================

    with st.spinner(
        "Calculating SHAP explanation..."
    ):

        try:

            # ------------------------------------------------
            # PREPARE BACKGROUND
            # ------------------------------------------------

            shap_background = (
                prepare_shap_background()
            )


            st.success(
                "✓ SHAP background prepared "
                "using 50 training samples."
            )


            # ------------------------------------------------
            # CREATE SHAP EXPLAINER
            # ------------------------------------------------

            shap_explainer = shap.Explainer(
                ensemble_predict_proba,
                shap_background,
                algorithm="permutation"
            )


            # ------------------------------------------------
            # CALCULATE SHAP
            # ------------------------------------------------

            shap_result = shap_explainer(
                input_model
            )


            st.success(
                "✓ Ensemble SHAP explanation generated."
            )


            # ------------------------------------------------
            # GET SHAP VALUES
            # ------------------------------------------------

            shap_values = shap_result.values


            # ------------------------------------------------
            # MULTI-CLASS SHAP
            # ------------------------------------------------

            if shap_values.ndim == 3:

                predicted_class_shap = (
                    shap_values[
                        0,
                        :,
                        predicted_class
                    ]
                )

            else:

                predicted_class_shap = (
                    shap_values[0]
                )


            # ====================================================
            # SHAP FEATURE TABLE
            # ====================================================

            shap_df = pd.DataFrame({

                "Feature":
                    feature_order,

                "SHAP Value":
                    predicted_class_shap,

                "Absolute Impact":
                    np.abs(
                        predicted_class_shap
                    )
            })


            shap_df = shap_df.sort_values(
                "Absolute Impact",
                ascending=False
            )


            # ====================================================
            # SUPPORTING FEATURES
            # ====================================================

            supporting_features = (
                shap_df[
                    shap_df["SHAP Value"] > 0
                ]
                .head(5)
            )


            # ====================================================
            # OPPOSING FEATURES
            # ====================================================

            opposing_features = (
                shap_df[
                    shap_df["SHAP Value"] < 0
                ]
                .sort_values(
                    "SHAP Value",
                    ascending=True
                )
                .head(5)
            )


            # ====================================================
            # WHY DID MODEL PREDICT THIS CLASS?
            # ====================================================

            st.subheader(
                "Why did the model predict this class?"
            )


            st.write(
                f"The ensemble predicted "
                f"**{predicted_disease}** with a "
                f"confidence of **{confidence:.2f}%**."
            )


            # ====================================================
            # SUPPORTING / OPPOSING
            # ====================================================

            col1, col2 = st.columns(2)


            with col1:

                st.markdown(
                    "### 🟢 Supporting Features"
                )


                if len(
                    supporting_features
                ) == 0:

                    st.write(
                        "No strong supporting features "
                        "were identified."
                    )

                else:

                    for _, row in (
                        supporting_features.iterrows()
                    ):

                        st.write(
                            f"• **{row['Feature']}** "
                            f"supported the prediction "
                            f"(SHAP: "
                            f"{row['SHAP Value']:.4f})"
                        )


            with col2:

                st.markdown(
                    "### 🔴 Opposing Features"
                )


                if len(
                    opposing_features
                ) == 0:

                    st.write(
                        "No strong opposing features "
                        "were identified."
                    )

                else:

                    for _, row in (
                        opposing_features.iterrows()
                    ):

                        st.write(
                            f"• **{row['Feature']}** "
                            f"opposed the prediction "
                            f"(SHAP: "
                            f"{row['SHAP Value']:.4f})"
                        )


            # ====================================================
            # TOP SHAP FEATURES
            # ====================================================

            st.subheader(
                "📊 Top Ensemble SHAP Feature Contributions"
            )


            display_shap_df = (
                shap_df
                .head(10)
                [
                    [
                        "Feature",
                        "SHAP Value"
                    ]
                ]
                .copy()
            )


            display_shap_df[
                "SHAP Value"
            ] = (
                display_shap_df[
                    "SHAP Value"
                ]
                .round(4)
            )


            st.dataframe(
                display_shap_df,
                use_container_width=True,
                hide_index=True
            )


            # ====================================================
            # SHAP BAR CHART
            # ====================================================

            st.subheader(
                "📈 SHAP Feature Importance"
            )


            plot_df = (
                shap_df
                .head(10)
                .sort_values(
                    "SHAP Value"
                )
            )


            fig, ax = plt.subplots(
                figsize=(10, 6)
            )


            ax.barh(
                plot_df["Feature"],
                plot_df["SHAP Value"]
            )


            ax.set_xlabel(
                "SHAP Value"
            )


            ax.set_ylabel(
                "Feature"
            )


            ax.set_title(
                "Top Features Influencing "
                f"{predicted_disease} Prediction"
            )


            plt.tight_layout()


            st.pyplot(
                fig
            )


            plt.close(fig)


            # ====================================================
            # SHAP NOTE
            # ====================================================

            st.info(
                "SHAP values describe how each feature "
                "contributed to the ensemble model's "
                "prediction for this patient. Positive "
                "values support the predicted class, while "
                "negative values oppose it. These values "
                "represent model behavior and should not "
                "be interpreted as independent medical "
                "diagnostic evidence."
            )


        except Exception as error:

            st.error(
                "SHAP explanation could not be generated."
            )

            st.error(
                str(error)
            )