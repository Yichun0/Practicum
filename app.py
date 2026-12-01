import streamlit as st


st.set_page_config(
    page_title="Cancer Cohort Data Assistant",
    page_icon="🧬",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* Only target the two top navigation page links */
    a[data-testid="stTopNavLink"] {
        padding: 0.55rem 1rem !important;
    }

    a[data-testid="stTopNavLink"] span {
        font-size: 1.1rem !important;
        font-weight: 700 !important;
    }
    a[data-testid="stHeader"] {
    min-height: 3.25rem !important;
    }   
    </style>
    """,
    unsafe_allow_html=True,
)

question_page = st.Page(
    "question_page.py",
    title="Ask about the Database",
    icon="💬",
    default=True,
)

requirements_page = st.Page(
    "dataset_requirements.py",
    title="Dataset Requirements",
    icon="📋",
)

selected_page = st.navigation(
    [question_page, requirements_page],
    position="top",
)

selected_page.run()