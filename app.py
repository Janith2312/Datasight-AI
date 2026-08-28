import pandas as pd
import streamlit as st


from services.data_handler import (
    load_data,
    get_summary
)


from services.pandasai_agent import (
    analyze_data
)


from services.vlm_agent import (
    analyze_image
)


from services.groq_service import (
    ask_groq
)


# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="DataSight AI",
    layout="wide"
)


# ---------------------------------
# TITLE
# ---------------------------------

st.title("DataSight AI")

st.write(
    "A mini multimodal AI data analyst "
    "using PandasAI, Groq and a VLM."
)


# ---------------------------------
# SESSION STATE
# ---------------------------------

if "df" not in st.session_state:
    st.session_state.df = None


# ---------------------------------
# FILE UPLOAD SECTION
# ---------------------------------

st.header("1. Upload Files")


col1, col2 = st.columns(2)


# ---------------------------------
# DATA FILE UPLOAD
# ---------------------------------

with col1:

    data_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"]
    )


# ---------------------------------
# IMAGE FILE UPLOAD
# ---------------------------------

with col2:

    image_file = st.file_uploader(
        "Upload Chart or Image",
        type=["png", "jpg", "jpeg"]
    )


# ---------------------------------
# LOAD DATASET
# ---------------------------------

if data_file is not None:

    try:

        df = load_data(data_file)

        st.session_state.df = df

        st.success(
            "Dataset loaded successfully!"
        )


        # -------------------------
        # DATASET PREVIEW
        # -------------------------

        st.subheader(
            "Dataset Preview"
        )

        st.dataframe(
            df.head()
        )


        # -------------------------
        # DATASET SUMMARY
        # -------------------------

        summary = get_summary(df)


        metric_col1, metric_col2 = st.columns(2)


        with metric_col1:

            st.metric(
                "Rows",
                summary["rows"]
            )


        with metric_col2:

            st.metric(
                "Columns",
                summary["columns"]
            )


        # -------------------------
        # COLUMN NAMES
        # -------------------------

        st.subheader(
            "Column Names"
        )

        st.write(
            summary["column_names"]
        )


        # -------------------------
        # DATA TYPES
        # -------------------------

        st.subheader(
            "Data Types"
        )

        st.write(
            summary["data_types"]
        )


        # -------------------------
        # MISSING VALUES
        # -------------------------

        st.subheader(
            "Missing Values"
        )

        st.write(
            summary["missing_values"]
        )


    except Exception as e:

        st.error(
            f"Error loading dataset: {e}"
        )


# ---------------------------------
# SHOW IMAGE
# ---------------------------------

if image_file is not None:

    st.subheader(
        "Uploaded Image"
    )

    st.image(
        image_file
    )


# ---------------------------------
# QUESTION SECTION
# ---------------------------------

st.divider()


st.header(
    "2. Ask a Question"
)


question = st.text_input(
    "Ask something about your data or image",
    placeholder=(
        "Example: Which region generated "
        "the highest revenue?"
    )
)


# ---------------------------------
# ANALYZE BUTTON
# ---------------------------------

if st.button(
    "Analyze",
    type="primary"
):


    # ---------------------------------
    # CHECK INPUTS
    # ---------------------------------

    has_data = (
        st.session_state.df is not None
    )


    has_image = (
        image_file is not None
    )


    # ---------------------------------
    # VALIDATION
    # ---------------------------------

    if not question:

        st.warning(
            "Please enter a question."
        )


    elif not has_data and not has_image:

        st.warning(
            "Please upload a dataset or image."
        )


    # =================================
    # DATA ONLY
    # =================================

    elif has_data and not has_image:

        try:

            st.info(
                "Running PandasAI with Direct Groq."
            )


            with st.spinner(
                "PandasAI is analyzing your data..."
            ):

                result = analyze_data(
                    st.session_state.df,
                    question
                )


            # -------------------------
            # DISPLAY RESULT
            # -------------------------

            st.subheader(
                "PandasAI Result"
            )


            if isinstance(
                result,
                pd.DataFrame
            ):

                st.dataframe(
                    result
                )

            else:

                st.write(
                    result
                )


            # -------------------------
            # GROQ EXPLANATION
            # -------------------------

            with st.spinner(
                "Groq is explaining the result..."
            ):


                explanation_prompt = f"""
The user asked:

{question}


PandasAI produced this result:

{result}


Explain the result clearly.

Do not invent facts, numbers,
or conclusions.

Only explain what is supported
by the PandasAI result.
"""


                explanation = ask_groq(
                    explanation_prompt
                )


            st.subheader(
                "Groq Explanation"
            )


            st.write(
                explanation
            )


        except Exception as e:

            st.error(
                f"Data analysis error: {e}"
            )


    # =================================
    # IMAGE ONLY
    # =================================

    elif has_image and not has_data:

        try:

            st.info(
                "Running VLM image analysis."
            )


            with st.spinner(
                "VLM is analyzing your image..."
            ):

                image_bytes = (
                    image_file.getvalue()
                )


                image_result = analyze_image(
                    image_bytes,
                    image_file.type,
                    question
                )


            st.subheader(
                "VLM Analysis"
            )


            st.write(
                image_result
            )


        except Exception as e:

            st.error(
                f"Image analysis error: {e}"
            )


    # =================================
    # DATA + IMAGE
    # =================================

    elif has_data and has_image:

        try:


            st.info(
                "Running multimodal analysis."
            )


            # -------------------------
            # PANDASAI
            # -------------------------

            with st.spinner(
                "PandasAI is analyzing the dataset..."
            ):

                data_result = analyze_data(
                    st.session_state.df,
                    question
                )


            # -------------------------
            # VLM
            # -------------------------

            with st.spinner(
                "VLM is analyzing the image..."
            ):

                image_bytes = (
                    image_file.getvalue()
                )


                image_result = analyze_image(
                    image_bytes,
                    image_file.type,
                    question
                )


            # -------------------------
            # GROQ SYNTHESIS
            # -------------------------

            with st.spinner(
                "Groq is combining both analyses..."
            ):


                synthesis_prompt = f"""
You are combining two analyses.

USER QUESTION:

{question}


DATA ANALYSIS:

{data_result}


IMAGE ANALYSIS:

{image_result}


Give a clear final answer.

If both analyses agree,
explain the conclusion.

If they disagree,
clearly explain the inconsistency.

Do not invent information.

Only use the information provided.
"""


                final_answer = ask_groq(
                    synthesis_prompt
                )


            # -------------------------
            # DISPLAY DATA RESULT
            # -------------------------

            st.subheader(
                "Data Analysis — PandasAI"
            )


            if isinstance(
                data_result,
                pd.DataFrame
            ):

                st.dataframe(
                    data_result
                )

            else:

                st.write(
                    data_result
                )


            # -------------------------
            # DISPLAY IMAGE RESULT
            # -------------------------

            st.subheader(
                "Image Analysis — VLM"
            )

            st.write(
                image_result
            )


            # -------------------------
            # FINAL RESULT
            # -------------------------

            st.subheader(
                "Final Combined Analysis — Groq"
            )


            st.success(
                final_answer
            )


        except Exception as e:

            st.error(
                f"Multimodal analysis error: {e}"
            )