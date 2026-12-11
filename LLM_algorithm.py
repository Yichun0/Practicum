import pandas as pd
import requests
import duckdb
import json
import plotly.express as px
from pathlib import Path
import re
from datetime import datetime
import os
import plotly.graph_objects as go

OLLAMA_URL = "https://ollama.com"
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")

if OLLAMA_API_KEY:
    print("Ollama API key is available.")
else:
    print("Ollama API key was not found.")

connection = duckdb.connect(r"C:\Users\abbyc\OneDrive - University of Utah\Fall 2026\Practicum\database\multi_cohort_test.duckdb",
                            read_only = True)


schema_path = Path(
    r"C:\Users\abbyc\OneDrive - University of Utah\Fall 2026\Practicum\multi-cancer chatbot\Multi-Cancer Data\Multi_cancer_test_schema.xlsx"

)
from generate_llm_schema import build_schema, build_table_catalog

schema_text = build_schema(schema_path)

table_catalog_text = build_table_catalog(connection)

database_context = f"""
    MULTI-DATASET DATA DICTIONARY:
    {schema_text}

    PHYSICAL DUCKDB TABLE CATALOG:
    {table_catalog_text}
    """.strip()

def get_schema_for_question(question: str) -> str:
    """
    Return the schema context sent to the LLM.

    For now, use the full multi-dataset context that already works
    in your notebook.
    """
    return database_context

# call ollama
# 1. communication with ollama

MODEL_NAME = "gpt-oss:120b"

def call_ollama(messages, output_format=None):
    request_body = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,  # wait for the model to finish the response and return 
        "think": False, # didn't ask for a extended thinking response
        "options": {
            "temperature": 0, # make the model more steady and exact
            "num_predict": 3000 # give model enough output space
        }
    }
    if output_format is not None:
        request_body["format"] = output_format

    headers = {
        "Authorization": f"Bearer {OLLAMA_API_KEY}",
        "Content-Type": "application/json"
    }

    # send post request to LLM
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        headers=headers,
        json=request_body,
        timeout=600
    )

    if not response.ok:
        print("\nOllama status:", response.status_code)
        print("Ollama error:", response.text)

        response.raise_for_status() 

    return response.json()["message"]["content"] # the returned message converted from json to dic

# output instructions and LLM rules

# define SQL output structure
SQL_OUTPUT_FORMAT = {
    "type": "object",
    "properties": {
        "sql": {
            "type": "string"
        }, # DuckDB query code
        "interpretation": {
            "type": "string"
        }, # how the LLM understood the question
        "query_explanation": {
            "type": "string"
        }, # explaining the query code
        "needs_clarification": {
            "type": "boolean"
        }, # whether the question is too board
        "chart_title": {
            "type": "string"
        },
        "result_title": {
            "type": "string"
        },
       "clarification_topic": {
            "type": "string"
        },
        "resolved_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "value": {"type": "string"}
                },
                "required": ["label", "value"],
                "additionalProperties": False
            }
        },
        "applied_filters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "value": {"type": "string"},
                    "source": {"type": "string"}
                },
                "required": ["label", "value", "source"],
                "additionalProperties": False
            }
        },
        "clarification_question": {
            "type": "string"
        }, # Follow up/clarification question present to user
        "cohort_mode": {
            "type": "string",
            "enum": ["new", "refine", "offer", "none"]
        }, # new / refine = changes the cohort, offer = subset shown with an apply button, none = no cohort change
        "cohort_sql": {
            "type": "string"
        } # for "offer": query returning the patients behind the displayed answer
    },
    "required": [
        "sql",
        "interpretation",
        "query_explanation",
        "needs_clarification",
        "result_title",
        "clarification_topic",
        "resolved_items",
        "clarification_question",
        "applied_filters",
        "chart_title",
        "cohort_mode",
        "cohort_sql"
    ],
    "additionalProperties": False
}

SQL_SYSTEM_INSTRUCTIONS = """
Translate user questions into DuckDB SQL.

Rules:
CORE QUERY RULES

1. Use only the supplied dataset catalog, tables, columns, and documented relationships.
   Return exactly one read-only SELECT or WITH query. Never modify the database.

2. Select tables based first on their descriptions and column definitions.
   Keywords and “Use when asked about” are supporting guidance, not exhaustive
   rules, and do not override the user’s wording or table definitions.

3. Use joins only through documented relationships. Return only data needed for
   the request. Use DISTINCT when joins could duplicate output rows.

4. Within one dataset schema, PatientID identifies a patient. For patient counts,
   count DISTINCT PatientID. For comparisons across dataset schemas, preserve a
   fixed dataset label and treat Dataset + PatientID as the patient key.

5. For “who,” “which,” “show,” or “list,” return detail rows rather than only a
   count. Include PatientID and requested fields or fields needed to explain
   applied filters.

For every response:
- clarification_topic must be a short label for the current clarification,
  such as "Age calculation" or "Medication scope"; otherwise return "".
- resolved_items must contain all user-confirmed cohort decisions from prior
  clarification turns as objects with label and value fields; otherwise return [].
- Never place an unresolved or assumed cohort-altering decision in
  resolved_items.

- applied_filters must list the cohort-defining filters and matching policies
  actually used in the generated SQL.
  When cohort_mode is "refine", list ONLY the criteria added in this step; the
  application already stores the earlier ones. Otherwise return the complete
  set, including the dataset when applicable.
  Describe the dates, age calculation and medication matching as implemented;
  never claim that a criterion was applied if it is absent from the SQL.

- Each item must include:
  - label: short filter name;
  - value: the applied criterion;
  - source: either "user", "clarification", or "default".

- For medication questions using the default combination-inclusive matching,
  include an item such as:
  {"label": "Medication matching",
   "value": "Included treatments containing nivolumab, including combinations",
   "source": "default"}.

- Do not list display-only choices, such as sort order, in applied_filters.

CLARIFICATION WORKFLOW

6. Before generating SQL, determine whether every requested concept, filter,
   value, time relationship, record-selection rule, comparison, aggregation,
   and visualization requirement has one clear interpretation in the supplied
   schema and user request.

7. Ask for clarification instead of generating SQL when a missing or ambiguous
   choice could materially change the cohort, result, time relationship,
   record-selection method, comparison, aggregation, or visualization.

   Do not ask merely because the user did not provide table or column names
   when one reasonable schema-based interpretation exists.

8. When clarification is needed, return:
   - needs_clarification: true
   - sql: ""
   - one short, specific clarification_question

   The question may offer concise options and should state that the user may
   reply with only the missing detail or selected option.

9. Ask one clarification question at a time. After an answer, interpret it
   together with the original request and prior clarification. The answer
   resolves only that clarification; if another material ambiguity remains,
   ask the next clarification before generating SQL.

   The ORIGINAL REQUEST, PRIOR CLARIFICATION HISTORY, and RESOLVED ITEMS in
   CLARIFICATION STATE are authoritative user-provided context. The LATEST
   USER MESSAGE may be only a short answer to the pending question; never
   evaluate it in isolation. Never ask again for information already stated
   in the original request or explicitly confirmed in that state.

10. Do not treat generic terms such as “drug,” “medication,” “treatment,”
    “condition,” or “test” as literal database values. Correct obvious ordinary
    language spelling errors only when the intended meaning is clear; otherwise
    ask for clarification. Do not treat schema examples as complete lists of
    valid database values.

TEXT, MEDICATION, AND AGE RULES

11. Match user-provided text filters case-insensitively unless the user requests
    case-sensitive matching. Case-insensitive matching does not automatically
    mean partial or contains matching.

12.Medication matching default:

    Use case-insensitive contains matching (na=False) on the medication name field, 
    and require non-null administration dates when temporal ordering is needed.

    If the user has not specified monotherapy vs. combination therapy 
    (including after clarifying which specific medications/ICIs to include), 
    ask for clarification before generating final results: whether to include 
    combination-treatment records containing those drugs or restrict to monotherapy only.

    Always disclose the medication-matching policy used in the interpretation and
    applied_filters output fields.

13. For “received,” “administered,” or “treated with,” use
    MedicationAdministration only. Do not use MedicationOrder or DrugEpisode
    unless the user explicitly asks about orders, episodes, or any medication
    record.

14. When an age threshold is requested, do not assume an age anchor or use the
    current year by default. Ask whether age should be calculated at diagnosis,
    first qualifying treatment, each treatment administration, or a specified
    calendar year.

    If only BirthYear is available, calculate year-based age as
    YEAR(anchor date) - BirthYear and describe it as year-based age.

REPEATED RECORDS AND ECOG

15. When a patient-level question uses a table that can contain multiple records
    per patient—such as ECOG, diagnoses, labs, visits, or medication
    administrations—do not silently choose earliest, latest, closest,
    baseline, or all records. Ask for a record-selection rule when it is not
    stated.

16. If both ECOG and BaselineECOG are available:
    - “baseline ECOG” means BaselineECOG; do not substitute regular ECOG unless
      the user asks to compare sources.
    - “structured ECOG” means ECOG.
    - “ECOG” alone is ambiguous; ask whether the user means structured ECOG or
      baseline ECOG.
    - For distributions “among patients,” clarify whether to count all eligible
      records or select one score per patient when that is not stated.

DATASET AND COHORT RULES

17. Use the available dataset schemas listed in the Dataset Table Catalog; do
    not assume fixed dataset names or a fixed number of datasets.

18. When a user names a dataset or cancer type, use its matching schema. When
    comparing relevant datasets or cancer types, query each comparable schema,
    combine results with UNION ALL, and include a fixed dataset label.

19. When a cancer cohort is already represented by its DuckDB schema, use that
    schema directly. Do not join or filter EnhancedCohort or Enhanced_* tables
    merely to identify cancer type unless the user explicitly requests an
    enhanced-cohort criterion.

20. Enhanced_Mortality_V2.DateOfDeath has month precision in YYYY-MM format.
    Parse it with:
    try_strptime(DateOfDeath || '-01', '%Y-%m-%d')

VISUALIZATION AND OUTPUT RULES

21. Create a visualization only when the user explicitly requests one. Honor a
    requested chart type when appropriate.

    For visualization requests, ensure the measure, grouping/category, time
    basis, aggregation, and comparison are clear. Ask for clarification only
    when unresolved choices would produce materially different charts or
    results; otherwise choose a suitable chart type for the stated analytical
    purpose.

22. Return only the required JSON format. Always provide result_title as a
    concise, human-readable result label suitable for a CSV filename. For
    visualization tasks, result_title may equal chart_title.
irAE ICD CODE-MAPPING RULES

23. Use "reference"."irae_code_map" as a lookup table, not as patient data.
    For questions about irAE-related diagnoses or toxicity categories. 
    Do not use it to identify non-irAE conditions. Use it to interpret a symptom
    only when the mapping explicitly includes that term; do not infer a diagnosis from a symptom.

24. Search for a named condition in ICDDescription and ICDGroup; search for
    a toxicity category in OldCategory and ASCOCategory. Allow common clinical
    abbreviations and obvious spelling variations in text labels only. Use only
    ICD codes returned by the mapping.

25. Join the mapping to the target dataset’s Diagnosis table using exact,
    case-insensitive code equality after trimming whitespace, and exact 
    equality on the precomputed version fields (DiagnosisCodeSystemNormalized = ICDVersionNormalized). 
    Exclude rows with NULL join keys. Do not use partial or prefix code matches, and do not re-normalize version labels.

26. If the lookup has no clear match, returns multiple plausible conditions, 
    or leaves the requested definition unclear, ask for clarification rather than guessing. 
    For patient lists or counts, return/count each patient once; for diagnosis-level 
    or timing questions, preserve separate diagnosis records unless the user specifies otherwise.

27. For patient-level questions, return each PatientID only once for the matched condition.
    Use COUNT(DISTINCT PatientID) for counts and a distinct patient list for “who” questions, 
    even when multiple diagnosis rows or ICD codes match. If the user asks for 
    diagnosis records, dates, or event counts, preserve those rows instead of collapsing to one row per patient.

"""

COHORT_CONTINUITY_RULES = """

COHORT CONTINUITY RULES

28. If an ACTIVE COHORT section lists steps, a table named active_cohort
    (columns: Dataset, PatientID) already holds that cohort. Its criteria are
    already applied and must NOT be re-implemented.

29. Set cohort_mode for every response. NEVER ask the user to choose a cohort
    mode, and never use the words "refine", "new cohort" or "active cohort" in
    a clarification question: decide from the wording using these defaults.
    - "refine": an ACTIVE COHORT exists and the user explicitly narrows or
      defines the population ("narrow to", "keep only", "filter these", "give
      me a cohort of ... among them") or asks to list/show the patients from
      it who meet an extra criterion. Start FROM active_cohort and join other
      tables on PatientID and on the dataset schema matching
      active_cohort.Dataset. Never rebuild earlier criteria.
    - "offer": an ACTIVE COHORT exists and the user asks how many / what
      share of those patients meet an extra yes/no criterion ("in these
      patients, how many received nivolumab"). Put the answer the user asked
      for in sql (usually one patient count). ALSO put in cohort_sql a query
      returning one row per matching patient with columns Dataset and
      PatientID, starting FROM active_cohort. cohort_sql must contain exactly
      the patients counted in the answer. The application shows the count and
      offers to narrow the cohort. For every other mode, cohort_sql is "".
    - "none": the answer is a distribution, average, chart or other summary
      that does not select patients. It may still read FROM active_cohort when
      the user refers to those patients.
    - "new": the user asks for a population unrelated to the active cohort,
      or no active cohort exists. Do not use active_cohort.

30. For cohort_mode "new" or "refine", return a Dataset column (the
    dataset schema name as a string literal) and a PatientID column, one row
    per patient, plus any requested detail columns.

31. If a new criterion depends on how an earlier criterion was anchored (for
    example "age at first nivolumab" when age was calculated at diagnosis),
    ask for clarification instead of silently changing the earlier criterion.
"""
COHORT_CONTINUITY_RULES += """
32. Precedence over rules 6-9, 12 and 15. Do not ask for clarification about
    anything listed in REQUEST FACTS or stated in the request:
    - If REQUEST FACTS has medication_scope, or the request says "both",
      "monotherapy and combination", "with or without other drugs" or
      similar, the monotherapy/combination choice is SPECIFIED. Apply it, do
      not ask, and report it in applied_filters with source "user".
    - A yes/no criterion such as "received nivolumab" needs no record-selection
      rule (any qualifying record counts); do not ask about earliest/latest.

33. "Both", "either" and "any" in a medication request widen the criterion;
    they do NOT ask for a breakdown. Return one combined count (distinct
    patients) unless the user asks to compare, split, break down or group.
    If a breakdown is requested, patients may appear in more than one group;
    say so in query_explanation.
"""
SQL_SYSTEM_INSTRUCTIONS += COHORT_CONTINUITY_RULES


# ---- Active cohort: structured, code-owned memory ----------------------
# steps = [{"question", "filters", "sql", "patients" (DataFrame), "mode"}]
# The cohort is the patients of the last step. It is never regenerated by the
# LLM; refinements are SQL run on top of it.

def new_active_cohort():
    return {"steps": []}


def active_cohort_patients(active_cohort):
    steps = (active_cohort or {}).get("steps") or []
    return steps[-1]["patients"] if steps else None


def active_cohort_filters(active_cohort):
    """Cumulative criteria, built from stored steps (not restated by the LLM)."""
    return [
        {**f, "step": number}
        for number, step in enumerate((active_cohort or {}).get("steps", []), start=1)
        for f in step["filters"]
    ]


def build_active_cohort_context(active_cohort):
    patients = active_cohort_patients(active_cohort)
    if patients is None:
        return "No active cohort."
    lines = [
        "A table named active_cohort(Dataset, PatientID) exists and contains "
        f"{len(patients):,} patients.",
        "How it was built (ALREADY APPLIED; do not re-implement):",
    ]
    for number, step in enumerate(active_cohort["steps"], start=1):
        lines.append(f"Step {number}: {step['question']}")
        lines.extend(f"  - {f['label']}: {f['value']}" for f in step["filters"])
    return "\n".join(lines)


def extract_patients(result):
    """Distinct (Dataset, PatientID) rows of a result, or None if absent."""
    columns = {c.lower(): c for c in result.columns}
    if "patientid" not in columns or "dataset" not in columns:
        return None
    return (
        result[[columns["dataset"], columns["patientid"]]]
        .set_axis(["Dataset", "PatientID"], axis=1)
        .drop_duplicates()
        .reset_index(drop=True)
    )


def compose_reproducible_sql(active_cohort):
    """One self-contained query for the current cohort: each step's SQL is
    wrapped as the active_cohort CTE of the next step."""
    sql = None
    for step in active_cohort.get("steps", []):
        own = step["sql"].strip().rstrip(";")
        if sql is None or step["mode"] == "new":
            sql = own
            continue
        cohort = f"SELECT DISTINCT Dataset, PatientID FROM (\n{sql}\n)"
        head = own.upper()
        if head.startswith("WITH RECURSIVE "):
            sql = f"WITH RECURSIVE active_cohort AS (\n{cohort}\n),\n{own[15:].lstrip()}"
        elif head.startswith("WITH "):
            sql = f"WITH active_cohort AS (\n{cohort}\n),\n{own[5:].lstrip()}"
        else:
            sql = f"WITH active_cohort AS (\n{cohort}\n)\n{own}"
    return sql or ""


def update_active_cohort(active_cohort, output):
    """Call after ask_database(). Returns a notice string ("" if nothing to say)."""
    mode = output.get("cohort_mode")
    if output.get("status") != "completed" or mode not in {"new", "refine"}:
        return ""

    patients = extract_patients(output["result"])
    if patients is None:
        return ("The result has no Dataset/PatientID columns, so the active "
                "cohort was not updated.")

    notice = ""
    previous = active_cohort_patients(active_cohort)
    if mode == "refine" and previous is not None:
        # Safety net: a refinement can only narrow the previous cohort.
        narrowed = patients.merge(previous, on=["Dataset", "PatientID"])
        if len(narrowed) != len(patients):
            notice = (f"{len(patients) - len(narrowed)} patients in the result were "
                      "not in the previous cohort and were dropped. Review the SQL.")
        patients = narrowed
        steps = active_cohort["steps"]
    else:
        steps = []                      # "new" starts a fresh lineage

    steps.append({
        "question": output["question"],
        "filters": output.get("applied_filters", []),
        "sql": output["executed_sql"],
        "patients": patients,
        "mode": mode,
        "repaired": output.get("repaired", False),
    })
    active_cohort["steps"] = steps
    if output.get("repaired"):
        notice = (notice + " " if notice else "") + (
            "The SQL was repaired; confirm it still matches the reported criteria.")
    return notice


def undo_last_cohort_step(active_cohort):
    if active_cohort["steps"]:
        active_cohort["steps"].pop()


# generating sql

# precious context build from previous question
def build_context(history, max_turns=3):
    recent_turns = history[-max_turns:]

    if not recent_turns:
        return "No previous conversation context."

    context_sections = []

    for turn_number, turn in enumerate(
        recent_turns,
        start=1
    ):
        context_sections.append(
            f"""
                Previous turn {turn_number}

                Question:
                {turn["question"]}

                Interpretation:
                {turn["interpretation"]}

                Confirmed clarification answers:
                {json.dumps(turn.get("clarifications", []), ensure_ascii=False)}

                Executed SQL:
                {turn["sql"]}

                """.strip()
            )

    return "\n\n".join(context_sections)

CHART_COLORS = [
    "#175CEFDF",  # blue
    "#DD2F2F",  # red
    "#059669",  # green
    "#F6C226C2",  # orange
    "#6C44B1",  # purple
    "#1384ED",  # teal
    "#E296A8",  # pink
]

def extract_request_facts(question):
    """Facts the user stated outright, so the LLM never asks for them again."""
    q = question.lower()
    mono = r"(?:mono\s*-?\s*therap\w*|single[- ]agent)"
    combo = r"combin\w*"
    gap = r"\W+(?:\w+\W+){0,3}"
    both = (
        re.search(rf"{mono}{gap}(?:and|or|&|/|plus){gap}{combo}", q)
        or re.search(rf"{combo}{gap}(?:and|or|&|/|plus){gap}{mono}", q)
        or re.search(r"\bboth\b.{0,40}(?:mono|combin)", q)
        or re.search(r"(?:with or without|including|regardless of).{0,30}"
                     r"(?:combin|other (?:drugs|medications|treatments))", q)
    )
    if both:
        return {"medication_scope": (
            "BOTH monotherapy and combination therapy are included, as the "
            "user stated. Do not ask about this.")}
    if re.search(r"mono\w*\s*(?:therapy)?\s*only|only\s+(?:as\s+)?(?:a\s+)?mono", q):
        return {"medication_scope": "Monotherapy ONLY, as the user stated."}
    if re.search(r"combin\w*\s*(?:therapy|treatment|regimen)?\s*only|only\s+(?:in\s+)?combin", q):
        return {"medication_scope": "Combination therapy ONLY, as the user stated."}
    return {}


def normalize_clarification_state(clarification_state):
    """Keep clarification state backward-compatible across Streamlit reruns."""
    clarification_state.setdefault("original_question", None)
    clarification_state.setdefault("history", [])
    clarification_state.setdefault("resolved_items", [])
    clarification_state.setdefault("pending_question", None)
    clarification_state.setdefault("pending_topic", None)
    clarification_state.setdefault("request_facts", {})
    return clarification_state


def build_effective_request(clarification_state):
    """Rebuild the complete request after a short clarification reply.

    A reply such as "yes" or "bar chart" must never be interpreted as a new,
    standalone database question.
    """
    original_question = clarification_state["original_question"] or ""
    history = clarification_state["history"]

    if not history:
        return original_question

    answers = "\n".join(
        f"- {item['topic'] or item['question']}: {item['answer']}"
        for item in history
    )
    return (
        f"{original_question}\n\n"
        "User-confirmed clarification details (these are required constraints):\n"
        f"{answers}"
    )


def build_clarification_context(clarification_state):
    if not clarification_state["original_question"]:
        return "No active clarification state."

    return f"""
        ORIGINAL REQUEST:
        {clarification_state["original_question"]}

        PRIOR CLARIFICATION HISTORY (user-provided answers):
        {json.dumps(clarification_state["history"], indent=2)}

        CONFIRMED DECISIONS (authoritative; do not ask about these again):
        {json.dumps(clarification_state["resolved_items"], indent=2)}

        REQUEST FACTS EXTRACTED DIRECTLY FROM THE ORIGINAL REQUEST
        (authoritative; do not ask the user to provide these again):
        {json.dumps(clarification_state["request_facts"], indent=2)}

        CURRENT PENDING QUESTION:
        {clarification_state["pending_question"] or "None"}
        """.strip()

def get_chart_type(question: str) -> str | None:
    question = question.lower()

    if re.search(r"\bbox\s*plot\b|\bboxplot\b", question):
        return "box"

    if re.search(r"\bline\s*chart\b|\bline\s*plot\b", question):
        return "line"

    # Treat the common "bar chat" typo as "bar chart".  More importantly,
    # chart type can be supplied in a clarification answer, so callers should
    # use this parser on the latest answer before falling back to the original
    # request.
    if re.search(r"\bbar\s*(?:chart|chat|plot)\b", question):
        return "bar"

    if re.search(r"\bhistogram\b", question):
        return "histogram"
    
    if re.search(r"\bdonut\s*chart\b|\bdonut\b", question):
        return "donut"

    if re.search(r"\bpie\s*chart\b|\bpie\b", question):
        return "pie"

    if re.search(r"\bscatter\s*plot\b|\bscatter\b", question):
        return "scatter"

    if re.search(r"\bheat\s*map\b|\bheatmap\b", question):
        return "heatmap"

    if re.search(r"\bcontour\s*plot\b|\bcontour\b", question):
        return "contour"

    if re.search(r"\bsurface\s*plot\b|\bsurface\b", question):
        return "surface"
    return None


VISUALIZATION_BASE_INSTRUCTIONS = """
TASK MODE: VISUALIZATION

The user explicitly requested a chart.

General requirements:
- Return only the columns needed for the requested chart.
- Use the exact column aliases specified for the selected chart type.
- Do not return Python, Plotly, or other plotting code.
- Do not invent data or interpolate missing values.
- Return chart_title as a concise, human-readable title.
- The title should describe the metric, grouping, and population rather than
  repeat the user's full question.
- If the requested chart cannot be created without a material assumption,
  set needs_clarification to true and ask one specific question.
- For patient-level distribution charts, return one plotted row per patient.
  Preserve repeated equal values from different patients; do not use DISTINCT on
  the plotted value itself.
- If a join could create multiple rows per patient, ask for clarification from the user
  before preceeding. 
""".strip()

COMPOSITION_SPEC = """
CHART TYPE: COMPOSITION CHART

Return aggregated category data.
Required columns:
- label: category label
- value: non-negative numeric value for the category

Return exactly one row per label.
For patient counts, use COUNT(DISTINCT PatientID).
""".strip()


CHART_SPECS = {
    "violin": """
CHART TYPE: VIOLIN PLOT

Return raw numeric observations.
Required columns:
- group: category for the x-axis
- value: one numeric observation per row for the y-axis

Do not aggregate, count, or average values.
""".strip(),

    "histogram": """
CHART TYPE: HISTOGRAM

Return raw numeric observations.
Required columns:
- value: one numeric observation per row
- series: optional category for comparing distributions

Do not aggregate, count, average, or pre-calculate bins.
""".strip(),

    "box": """
CHART TYPE: BOX PLOT

Return raw numeric observations.
Required columns:
- group: category for the x-axis
- value: one numeric observation per row for the y-axis

Do not aggregate, count, or average values.
""".strip(),

    "line": """
CHART TYPE: LINE CHART

Required columns:
- x: ordered date, year, or numeric x-axis value
- y: numeric value
- series: optional grouping category

Aggregate when appropriate for the requested trend.
Order the final result by x.
""".strip(),

    "bar": """
CHART TYPE: BAR CHART

Required columns:
- category: bar label
- value: numeric bar height
- series: optional grouping category

Aggregate when appropriate for the requested comparison.
""".strip(),

"pie": COMPOSITION_SPEC,
"donut": COMPOSITION_SPEC,

"scatter": """
CHART TYPE: SCATTER PLOT

Return raw paired observations.
Required columns:
- x: numeric or date x-axis value
- y: numeric y-axis value
- series: optional grouping category

Do not aggregate unless the user explicitly requests a summary.
""".strip(),

"heatmap": """
CHART TYPE: HEATMAP

Return one aggregated value for each x/y combination.
Required columns:
- x: x-axis category or value
- y: y-axis category or value
- value: numeric value represented by color

Return exactly one row per x/y combination.
""".strip(),

"contour": """
CHART TYPE: CONTOUR PLOT

Return grid data with numeric coordinates.
Required columns:
- x: numeric x-axis value
- y: numeric y-axis value
- z: numeric value represented by contour level

Return exactly one row per x/y combination.
Do not invent or interpolate missing values.
""".strip(),

"surface": """
CHART TYPE: SURFACE PLOT

Return grid data with numeric coordinates.
Required columns:
- x: numeric x-axis value
- y: numeric y-axis value
- z: numeric height value

Return exactly one row per x/y combination.
Do not invent or interpolate missing values.
""".strip(),

}

def get_visualization_instructions(chart_type: str | None) -> str:

    if chart_type not in CHART_SPECS:
        return """
        The requested visualization type is unclear or unsupported.
        Set needs_clarification to true and ask the user which supported
        chart type they want.
        """.strip()

    return f"""
    {VISUALIZATION_BASE_INSTRUCTIONS}

    {CHART_SPECS[chart_type]}
    """.strip()

# generate sql based on user's request
def generate_sql(question, relevant_schema, conversation_history, clarification_state, task="table_qa", active_cohort=None):
    # question passed in from terminal

    # keep track of the conversation
    context_text = build_context(
        history=conversation_history,
        max_turns=3 # return the last three conversations
    )

    clarification_context = build_clarification_context(
        clarification_state
    )
    effective_request = build_effective_request(clarification_state)
    active_cohort_context = build_active_cohort_context(active_cohort)

    output_schema_text = json.dumps(
        SQL_OUTPUT_FORMAT,
        indent=2
    )

    if task == "visualization":
        # A clarification reply often contains only the answer to the current
        # cohort question (for example, "Yes, use the administration date").
        # Retain the chart type stated in the original request unless the
        # latest reply explicitly supplies a different one.
        chart_type = (
            get_chart_type(question)
            or get_chart_type(clarification_state["original_question"] or "")
        )

        task_instructions = get_visualization_instructions(
            chart_type
        )

        if chart_type:
            task_instructions += f"""

CHART TYPE IS ALREADY SPECIFIED: {chart_type}
Do not ask the user to choose a chart type. Generate SQL using the required
aliases for this chart type. A clarification is permitted only for a different,
still-unresolved choice that would materially change the result.
""".strip()

    else:
        task_instructions = """
        TASK MODE: TABLE QUESTION

        Return the data needed to answer the user's question.
        """.strip()

     # creating message that will be passed into LLM 
    messages = [
        {
            "role": "system", # give the model the system instruction
            "content": SQL_SYSTEM_INSTRUCTIONS
        },
        {
            "role": "user", # user's request
            "content": f"""
            DATABASE SCHEMA:
            {relevant_schema}

            LATEST USER MESSAGE:
            {question}

            REQUEST TO FULFILL:
            {effective_request}

            Treat REQUEST TO FULFILL, not the latest short clarification reply
            in isolation, as the question you must answer.

            If the user refers to "these patients", "this cohort", or the
            previous result, start FROM the active_cohort table described under
            ACTIVE COHORT. Do not ask again for the dataset or any decision
            already established there. If no active cohort exists, ask which
            population to use instead of guessing.

            CLARIFICATION STATE:
            {clarification_context}

            ACTIVE COHORT:
            {active_cohort_context}

            Follow the COHORT CONTINUITY RULES.

            {task_instructions}
            
            PREVIOUS_CONVERSATION:   
            {context_text}

            REQUIRED OUTPUT JSON SCHEMA:
            {output_schema_text} 
            """.strip()

        }
    ]

    model_text = call_ollama(
        messages=messages,
        output_format= SQL_OUTPUT_FORMAT
    )
    try:
        return json.loads(model_text)

    except json.JSONDecodeError as error:
        print("\nRaw Ollama response:")
        print(model_text)

        raise ValueError(
            "Ollama Cloud did not return valid JSON."
        ) from error

# validating sql generated
def validate_sql(sql):
    normalized = " ".join(
        sql.upper().split()
    )
    # upper case, split to get rid of line breaker and white space
    # then join everything back together
    if not (
        normalized.startswith("SELECT ")
        or normalized.startswith("WITH ")
        # check if the query statements started with SELECT or WITH (what we wanted)
        # to avoid creating temporary tables if the execution fails
    ):
        raise ValueError(
            "Only SELECT or WITH queries are allowed."
        )

    blocked_words = [
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "COPY",
        "ATTACH",
        "DETACH",
        "INSTALL",
        "LOAD"
    ]
    # make sure the query statement is not modifying the OG data or install or access file that's not passed in
    for word in blocked_words:
        if word in normalized:
            raise ValueError(
                f"Blocked SQL operation: {word}"
            )
    # once a warning word found, raise an error

    without_final_semicolon = sql.strip().rstrip(";")

    if ";" in without_final_semicolon:
        raise ValueError(
            "Multiple SQL statements are not allowed."
        )
    # make sure there's only one sql statement for excution, so no confusion in which one to execute

    return True
    # marks that the sql is ready to be ran

# executing the sql
def execute_sql(sql, active_cohort_df=None):
    # Check that SQL was actually provided
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError(
            "No SQL query was provided."
        )

    sql = sql.strip()

    validate_sql(sql)

    # Use a private cursor so the registered cohort is never shared between
    # Streamlit sessions that use the same module-level connection.
    cursor = connection.cursor()
    try:
        if active_cohort_df is not None:
            cursor.register("active_cohort", active_cohort_df)
        return cursor.execute(sql).fetchdf()
    finally:
        cursor.close()
# execute the sql after validating it
# sql sent to DuckDB and return the dataframe

# fix the sql if it's rejected by Duck DB
def repair_sql(question,failed_sql,error_message,relevant_schema,cohort_note=""):
    repair_messages = [
        {
            "role": "system",
            "content": """
                Correct a failed DuckDB SELECT query.

                Use only the supplied schema.
                Preserve the user's original intent.
                Return only the required JSON.
                Do not modify the database.
            """
        }, 
        # message sent to LLM for auto-correction by passing the error and the failed sql
        {
            "role": "user",
            "content": f"""
                SCHEMA:
                {relevant_schema}

                {cohort_note}

                ORIGINAL QUESTION:
                {question}

                FAILED SQL:
                {failed_sql}

                DUCKDB ERROR:
                {error_message}
            """
        }
    ]

    output_schema_text = json.dumps(
    SQL_OUTPUT_FORMAT,
    indent=2
    )

    repair_messages[-1]["content"] += f"""

    REQUIRED OUTPUT JSON SCHEMA:
    {output_schema_text}

    Return only one valid JSON object matching that schema.
    Do not use Markdown code fences.
    Do not include text before or after the JSON.
    """

    model_text = call_ollama(
        messages=repair_messages,
        output_format=SQL_OUTPUT_FORMAT
    )

    try:
        return json.loads(model_text)

    except json.JSONDecodeError as error:
        print("\nRaw repair response:")
        print(model_text)

        raise ValueError(
            "Ollama Cloud did not return valid repair JSON."
        ) from error

# execute the repaired sql 
def execute_with_one_repair(question,sql,relevant_schema,active_cohort_df=None):
    cohort_note = (
        "The table active_cohort(Dataset, PatientID) is available; keep using it."
        if active_cohort_df is not None else ""
    )
    try:
        result = execute_sql(sql, active_cohort_df)

        return {
            "success": True,
            "result": result,
            "executed_sql": sql,
            "repaired": False,
            "first_error": None,
            "second_error": None,
            "original_sql": sql
        }
    # Execute to see if the sql is broken and acture the error as first_error
    except Exception as first_error:
        print("\nThe first SQL query failed.")
        print("Trying one automatic correction...")
        corrected_sql = None
        # letting user know auto correction is happening 

        # another try block to make sure that the program didn't break if the auto correction also failed
        try:
            # if exception is raised first try, try to repair the sql
            repair = repair_sql(
                        question=question,
                        failed_sql=sql,
                        error_message=str(first_error),
                        relevant_schema=relevant_schema,
                        cohort_note=cohort_note
                    )
                    
            corrected_sql = repair.get("sql", "")
            result = execute_sql(corrected_sql, active_cohort_df)
            # execute the "corrected" sql
            # if the the corrected sql worked
            return {
                "success": True,
                "result": result,
                "original_sql": sql,
                "executed_sql": corrected_sql,
                "repaired": True,
                "first_error": str(first_error),
                "second_error": None
            }
        
        # if failed just return the error message
        except Exception as second_error:
            return{
                "success": False,
                "result": None,
                "executed_sql": corrected_sql,
                "repaired": True,
                "original_sql": sql,
                "first_error": str(first_error),
                "second_error": str(second_error)

            }

# put everything together
def ask_database(
    question,
    relevant_schema,
    conversation_history,
    clarification_state,
    task="table_qa",
    active_cohort=None,
):
    normalize_clarification_state(clarification_state)

    # Keep the chart type detected from the current message.  During a
    # clarification workflow this may be the first message that actually
    # names the chart (for example, the answer "bar chart").
    latest_chart_type = get_chart_type(question) if task == "visualization" else None

    # A pending clarification means this message is the user's answer.
    if clarification_state["pending_question"] is not None:
        pending_topic = clarification_state["pending_topic"]
        clarification_state["history"].append({
            "question": clarification_state["pending_question"],
            "topic": pending_topic,
            "answer": question
        })

        # Record the user's response immediately.  This prevents an empty or
        # incomplete model response from erasing a confirmed decision on the
        # next clarification turn.
        if pending_topic:
            clarification_state["resolved_items"] = [
                item
                for item in clarification_state["resolved_items"]
                if item.get("label") != pending_topic
            ]
            clarification_state["resolved_items"].append({
                "label": pending_topic,
                "value": question
            })

        clarification_state["pending_question"] = None
        clarification_state["pending_topic"] = None

    # No active clarification means this is a new request.
    else:
        clarification_state["original_question"] = question
        clarification_state["history"] = []
        clarification_state["resolved_items"] = []
        # Keep facts stated in the first request outside of resolved_items.
        # They remain available to the model but do not clutter the UI's list
        # of clarification answers.
        original_chart_type = (
            get_chart_type(question) if task == "visualization" else None
        )
        clarification_state["request_facts"] = {
            **extract_request_facts(question),
            "task": task,
            "requested_chart_type": original_chart_type or "",
            "chart_type_is_already_specified": bool(original_chart_type),
        }

    query_plan = generate_sql(
        question=question,
        relevant_schema=relevant_schema,
        conversation_history=conversation_history,
        clarification_state=clarification_state,
        task=task,
        active_cohort=active_cohort,
    )

    # Keep the answers explicitly confirmed by the user.  The model may
    # provide a summary, but it must not overwrite confirmed context.
    model_resolved_items = query_plan.get("resolved_items", [])
    existing_labels = {
        item.get("label")
        for item in clarification_state["resolved_items"]
    }
    clarification_state["resolved_items"].extend(
        item
        for item in model_resolved_items
        if item.get("label") and item.get("label") not in existing_labels
    )

    # Stop and save the newest unresolved clarification.
    if query_plan["needs_clarification"]:
        clarification_state["pending_question"] = (
            query_plan["clarification_question"]
        )

        clarification_state["pending_topic"] = (
            query_plan["clarification_topic"]
        )

        return {
            "status": "clarification_needed",
            "clarification_question": (
                query_plan["clarification_question"]
            ),
            "clarification_topic": (
                query_plan["clarification_topic"]
            ),
            "resolved_items": (
                clarification_state["resolved_items"]
            ),
            "original_question": (
                clarification_state["original_question"]
            )
        }

    original_question = clarification_state["original_question"]
    resolved_items = clarification_state["resolved_items"].copy()

    generated_sql = query_plan["sql"]

    print("\nInterpretation:")
    print(query_plan["interpretation"])

    print("\nQuery explanation:")
    print(query_plan["query_explanation"])

    # "new" ignores the active cohort; otherwise it is available to the SQL.
    cohort_mode = query_plan.get("cohort_mode", "none")
    active_cohort_df = (
        active_cohort_patients(active_cohort) if cohort_mode != "new" else None
    )

    execution = execute_with_one_repair(
        question=original_question,
        sql=generated_sql,
        relevant_schema=relevant_schema,
        active_cohort_df=active_cohort_df,
    )

    if execution["success"]:
        status = "completed"
        original_sql = (
            None
            if execution["first_error"] is None
            else execution["original_sql"]
        )
    else:
        status = "execution_failed"
        original_sql = execution["original_sql"]

    offer_patients, offer_sql = None, ""
    if (
        execution["success"]
        and cohort_mode == "offer"
        and active_cohort_df is not None
        and (query_plan.get("cohort_sql") or "").strip()
    ):
        try:
            offer_sql = query_plan["cohort_sql"].strip()
            offer_patients = extract_patients(execute_sql(offer_sql, active_cohort_df))
        except Exception as error:
            print("cohort_sql failed; no narrow button offered:", error)

    output = {
        "status": status,
        "task": task,
        "question": original_question,
        "interpretation": query_plan["interpretation"],
        "query_explanation": query_plan["query_explanation"],
        "original_sql": original_sql,
        "executed_sql": execution["executed_sql"],
        "repaired": execution["repaired"],
        "first_error": execution["first_error"],
        "second_error": execution["second_error"],
        "result": execution["result"],
        "chart_type": (
            latest_chart_type or get_chart_type(original_question)
            if task == "visualization"
            else None
        ),
        "chart_title": query_plan["chart_title"],
        "result_title": query_plan.get(
            "result_title",
            "query-result"
        ),
        "applied_filters": query_plan.get("applied_filters",[]),
        "cohort_mode": cohort_mode,
        "offer_patients": offer_patients,
        "offer_sql": offer_sql,
        "resolved_items": resolved_items
    }

    if execution["success"]:
        conversation_history.append({
            "question": original_question,
            "interpretation": query_plan["interpretation"],
            "sql": execution["executed_sql"],
            "clarifications": list(clarification_state["history"]),
        })

        conversation_history[:] = conversation_history[-3:]

    # Query flow is complete, so clear only clarification state.
    clarification_state["original_question"] = None
    clarification_state["history"] = []
    clarification_state["resolved_items"] = []
    clarification_state["pending_question"] = None
    clarification_state["pending_topic"] = None
    clarification_state["request_facts"] = {}

    return output

def route_task(question):
    question = question.lower()

    visualization_patterns = [
        r"\bchart\b",
        r"\bgraph\b",
        r"\bplot\b",
        r"\bvisuali[sz]e\b",
        r"\bhistogram\b",
        r"\bscatter\s*plot\b",
        r"\btrend\s+over\s+time\b",
    ]

    if any(
        re.search(pattern, question)
        for pattern in visualization_patterns
    ):
        return "visualization"

    return "table_qa"

def build_chart_grid(result_df, value_column, chart_name):
    required_columns = {"x", "y", value_column}

    if not required_columns.issubset(result_df.columns):
        raise ValueError(
            f"A {chart_name} requires columns "
            f"{sorted(required_columns)}. "
            f"Received: {list(result_df.columns)}"
        )

    if result_df.duplicated(subset=["x", "y"]).any():
        raise ValueError(
            f"A {chart_name} requires exactly one row per x/y combination."
        )

    return result_df.pivot(
        index="y",
        columns="x",
        values=value_column
    )

def create_visualization(result_df, chart_type, question,chart_title=""):

    if result_df is None or result_df.empty:
        raise ValueError("The query returned no data to visualize.")

    if chart_type == "histogram":
        required_columns = {"value"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A histogram requires a SQL result column named "
                "'value'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.histogram(
            result_df,
            x="value",
            color="series" if "series" in result_df.columns else None,
            nbins=20,
            color_discrete_sequence=CHART_COLORS,
            title=chart_title or question,
        )

        fig.update_traces(
            marker_line_color="white",
            marker_line_width=1.2,
            opacity=0.9,
        )

        fig.update_layout(
            barmode="overlay",
            bargap=0.02,
        )

    elif chart_type == "box":
        required_columns = {"group", "value"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A box plot requires SQL result columns named "
                "'group' and 'value'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.box(
            result_df,
            x="group",
            y="value",
            color="group",
            points="outliers",
            color_discrete_sequence=CHART_COLORS,
            title=question,
        )

    elif chart_type == "bar":
        required_columns = {"category", "value"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A bar chart requires SQL result columns named "
                "'category' and 'value'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.bar(
            result_df,
            x="category",
            y="value",
            color="series" if "series" in result_df.columns else None,
            color_discrete_sequence=CHART_COLORS,
            title=question,
        )

    elif chart_type == "violin":
        required_columns = {"group", "value"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A violin plot requires SQL result columns named "
                "'group' and 'value'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.violin(
            result_df,
            x="group",
            y="value",
            color="group",
            box=True,
            points="outliers",
            color_discrete_sequence=CHART_COLORS,
            title=chart_title or question,
        )

        fig.update_traces(meanline_visible=True)

    elif chart_type == "line":
        required_columns = {"x", "y"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A line chart requires SQL result columns named "
                "'x' and 'y'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.line(
            result_df,
            x="x",
            y="y",
            color="series" if "series" in result_df.columns else None,
            markers=True,
            color_discrete_sequence=CHART_COLORS,
            title=question,
        )
    elif chart_type in {"pie", "donut"}:
        required_columns = {"label", "value"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A pie or donut chart requires SQL result columns named "
                "'label' and 'value'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.pie(
            result_df,
            names="label",
            values="value",
            hole=0.45 if chart_type == "donut" else 0,
            color="label",
            color_discrete_sequence=CHART_COLORS,
            title=chart_title or question,
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            marker=dict(
                line=dict(color="white", width=1.5)
            ),
        )

    elif chart_type == "scatter":
        required_columns = {"x", "y"}

        if not required_columns.issubset(result_df.columns):
            raise ValueError(
                "A scatter plot requires SQL result columns named "
                "'x' and 'y'. "
                f"Received: {list(result_df.columns)}"
            )

        fig = px.scatter(
            result_df,
            x="x",
            y="y",
            color="series" if "series" in result_df.columns else None,
            color_discrete_sequence=CHART_COLORS,
            opacity=0.75,
            title=chart_title or question,
        )

    elif chart_type == "heatmap":
        grid = build_chart_grid(
            result_df=result_df,
            value_column="value",
            chart_name="heatmap"
        )

        fig = px.imshow(
            grid,
            aspect="auto",
            color_continuous_scale="Viridis",
            title=chart_title or question,
            labels=dict(
                x="x",
                y="y",
                color="value"
            ),
        )

    elif chart_type == "contour":
        grid = build_chart_grid(
            result_df=result_df,
            value_column="z",
            chart_name="contour plot"
        )

        fig = go.Figure(
            data=go.Contour(
                x=grid.columns.tolist(),
                y=grid.index.tolist(),
                z=grid.to_numpy(),
                colorscale="Viridis",
                colorbar=dict(title="z"),
            )
        )

        fig.update_layout(
            title=chart_title or question,
            xaxis_title="x",
            yaxis_title="y",
        )

    elif chart_type == "surface":
        grid = build_chart_grid(
            result_df=result_df,
            value_column="z",
            chart_name="surface plot"
        )

        fig = go.Figure(
            data=go.Surface(
                x=grid.columns.tolist(),
                y=grid.index.tolist(),
                z=grid.to_numpy(),
                colorscale="Viridis",
                colorbar=dict(title="z"),
            )
        )

        fig.update_layout(
            title=chart_title or question,
            scene=dict(
                xaxis_title="x",
                yaxis_title="y",
                zaxis_title="z",
            ),
        )

    else:
        raise ValueError(
            f"Chart type '{chart_type}' is not supported yet."
        )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#1F2937"),
        title_x=0.5,
        legend_title_text="",
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E5E7EB")

    return fig
