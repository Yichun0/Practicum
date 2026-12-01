import streamlit as st

st.markdown(
    """
    <style>
    /* Reduce the blank space below the top navigation */
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.5rem !important;
    }

    /* Slightly reduce body-text size */
    [data-testid="stMainBlockContainer"] p,
    [data-testid="stMainBlockContainer"] li {
        font-size: 0.95rem;
    }

    [data-testid="stMainBlockContainer"] h1 {
        font-size: 2rem;
    }

    [data-testid="stMainBlockContainer"] h2 {
        font-size: 1.4rem;
    }

    [data-testid="stMainBlockContainer"] h3 {
        font-size: 2.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Dataset Requirements")
st.caption(
    "Prepare clean table files and a data dictionary. "
    "The application will build the DuckDB database, table catalog, and "
    "LLM-ready schema automatically."
)

st.divider()

st.subheader("How a dataset becomes queryable")

step_1, step_2, step_3 = st.columns(3)

with step_1:
    st.markdown("### 1. Upload")
    st.write(
        "CSV table files and one consolidated Excel data dictionary "
        "covering all uploaded cohorts."
    )

with step_2:
    st.markdown("### 2. Build")
    st.write(
        "The system validates files, applies data types, and creates "
        "typed DuckDB tables."
    )

with step_3:
    st.markdown("### 3. Ask questions")
    st.write(
        "The assistant uses the data dictionary and database catalog "
        "to generate and run SQL."
    )

st.divider()

csv_column, excel_column = st.columns(2)

with csv_column:
    st.subheader("CSV Table Requirements")

    st.markdown(
        """
- Provide one CSV file for each table.
- Each CSV must include a header row.
- CSV column names must match the data dictionary.
- Dates, numbers, Boolean values, and coded values must use consistent formats.
- Missing values should follow one documented policy.
- Patient identifiers should be available when tables need to be linked.
- Review accidental duplicate rows before upload.

"""
    )

with excel_column:
    st.subheader("Excel Data Dictionary Requirements")

    st.markdown(
        """
Provide one Excel workbook documenting every uploaded table across all cohorts.
The workbook must include:

**`Tables` sheet**

- Table name
- Table description
- Keywords or common user terms, when available

**`columns` sheet**

- Table name
- Field name
- Field type
- Field description
- Nullable status
- Key information
- Example values
- Allowed coded values, when applicable
"""
    )

st.divider()

st.subheader("Multiple Cancer Cohorts")

st.markdown(
    """
Different cancer cohorts may contain tables with the same names, such as
`Demographics` or `Diagnosis`. They do not need to be renamed.

The system imports each cohort into its own DuckDB schema, keeping identical
table names separate:
"""
)

st.code(
    """
headandneck."Demographics"
bladder."Demographics"
melanoma."Demographics"
""",
    language="sql",
)

st.markdown(
    """
For multiple cohorts, each cohort should have its own folder and preferably
its own Excel data dictionary:
"""
)

st.code(
    """
upload/
├── headandneck/
│   ├── data_dictionary.xlsx
│   ├── Demographics.csv
│   └── MedicationAdministration.csv
│
└── bladder/
    ├── data_dictionary.xlsx
    ├── Demographics.csv
    └── Diagnosis.csv
""",
    language="text",
)

st.info(
    "The system automatically creates a physical table catalog after import. "
    "This confirms which schemas, tables, columns, and DuckDB data types "
    "actually exist before the assistant answers questions."
)

st.subheader("Before Uploading")

st.checkbox("CSV files are cleaned and consistently formatted")
st.checkbox("CSV headers match the Excel data dictionary")
st.checkbox("Each table and field is documented in the workbook")
st.checkbox("Field types, key fields, and missing-value rules are documented")
st.checkbox("Each cancer cohort is clearly identified")