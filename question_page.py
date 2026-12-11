import streamlit as st

import re
from datetime import datetime
import pandas as pd


def format_dates_for_display(result_df: pd.DataFrame) -> pd.DataFrame:
    display_df = result_df.copy()

    for column in display_df.columns:
        if pd.api.types.is_datetime64_any_dtype(display_df[column]):
            display_df[column] = (
                display_df[column]
                .dt.strftime("%Y-%m-%d")
            )

    return display_df


def make_download_filename(result_title: str) -> str:
    short_name = re.sub(
        r"[^a-z0-9]+",
        "-",
        result_title.lower()
    ).strip("-")

    short_name = short_name[:60] or "query-result"

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    return f"{short_name}_{timestamp}.csv"

from LLM_algorithm import (
    active_cohort_patients,
    ask_database,
    compose_reproducible_sql,
    extract_patients,
    new_active_cohort,
    undo_last_cohort_step,
    update_active_cohort,
    create_visualization,
    get_schema_for_question,
    route_task,
)


st.set_page_config(
    page_title="Cancer Cohort Query Assistant",
    layout="wide"
)


# ----------------------------
# Session-state setup
# ----------------------------

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "display_history" not in st.session_state:
    st.session_state.display_history = []

if "active_cohort" not in st.session_state:
    st.session_state.active_cohort = new_active_cohort()

if "cohort_summary_notice" not in st.session_state:
    st.session_state.cohort_summary_notice = ""

if "latest_output" not in st.session_state:
    st.session_state.latest_output = None

if "latest_question" not in st.session_state:
    st.session_state.latest_question = None

if "clear_question_input" not in st.session_state:
    st.session_state.clear_question_input = False

if "clarification_state" not in st.session_state:
    st.session_state.clarification_state = {
        "original_question": None,
        "history": [],
        "resolved_items": [],
        "pending_question": None,
        "pending_topic": None,
        "request_facts": {}
    }
# ----------------------------
# Sidebar: prior questions
# ----------------------------

with st.sidebar:
    st.header("Active Cohort")
    st.checkbox(
        "Build on the active cohort",
        value=True,
        key="build_on_cohort",
        disabled=st.session_state.clarification_state["pending_question"] is not None,
        help="On: new questions narrow the active cohort. Off: every question starts fresh.",
    )

    _patients = active_cohort_patients(st.session_state.active_cohort)
    if _patients is None:
        st.caption("No active cohort yet.")
    else:
        st.metric("Patients", f"{len(_patients):,}")
        for step_number, step in enumerate(st.session_state.active_cohort["steps"], start=1):
            with st.expander(f"Step {step_number}: {step['question'][:45]}"):
                for f in step["filters"]:
                    st.write(f"• {f['label']}: {f['value']}")
                st.caption(f"{len(step['patients']):,} patients after this step")
                st.code(step["sql"], language="sql")

        with st.expander("Full SQL for the current cohort"):
            st.caption("Self-contained: each step is nested into the next.")
            st.code(compose_reproducible_sql(st.session_state.active_cohort), language="sql")

        undo_col, reset_col = st.columns(2)
        if undo_col.button("Undo last step"):
            undo_last_cohort_step(st.session_state.active_cohort)
            st.rerun()
        if reset_col.button("New cohort"):
            st.session_state.active_cohort = new_active_cohort()
            st.rerun()

    if st.session_state.cohort_summary_notice:
        st.warning(st.session_state.cohort_summary_notice)

    st.divider()
    st.header("Previous Questions")

    if st.button("Clear Conversation"):
        st.session_state.conversation_history = []
        st.session_state.display_history = []
        st.session_state.clarification_state = {
            "original_question": None,
            "history": [],
            "resolved_items": [],
            "pending_question": None,
            "pending_topic": None,
            "request_facts": {}
        }
        st.session_state.latest_output = None
        st.session_state.latest_question = None
        st.session_state.active_cohort = new_active_cohort()
        st.session_state.cohort_summary_notice = ""
        st.rerun()

    if not st.session_state.display_history:
        st.caption("No completed questions yet.")

    else:
        selected_index = st.selectbox(
            "Choose a previous question",
            options=list(
                range(len(st.session_state.display_history))
            ),
            index=None,
            placeholder="Select a saved question...",
            format_func=lambda index: (
                f"{index + 1}. "
                f"{st.session_state.display_history[index]['question'][:60]}"
            ),
        )

        if selected_index is not None:
            item = st.session_state.display_history[
                selected_index
            ]

            st.markdown("**Question**")
            st.write(item["question"])

            if item["status"] == "clarification_needed":
                st.warning(
                    item.get(
                        "clarification_question",
                        "Clarification was needed."
                    )
                )

            elif item["status"] == "completed":
                with st.expander("Interpretation"):
                    st.write(item.get("interpretation", ""))

                with st.expander("Query Explanation"):
                    st.write(item.get("query_explanation", ""))

                with st.expander("Generated SQL"):
                    st.code(
                        item.get("executed_sql", ""),
                        language="sql"
                    )

                history_result = item.get("result")

                if history_result is not None:
                    with st.expander("Query Result"):
                        history_display_df = format_dates_for_display(
                            history_result
                        )

                        st.dataframe(
                            history_display_df,
                            use_container_width=True,
                        )

                if (
                    item.get("task") == "visualization"
                    and history_result is not None
                ):
                    with st.expander("Visualization"):
                        try:
                            history_figure = create_visualization(
                                result_df=history_result,
                                chart_type=item.get("chart_type"),
                                question=item["question"],
                                chart_title=item.get(
                                    "chart_title",
                                    ""
                                ),
                            )

                            st.plotly_chart(
                                history_figure,
                                use_container_width=True,
                                config={"displaylogo": False},
                            )

                        except Exception as error:
                            st.caption(
                                f"Saved chart could not be displayed: {error}"
                            )

            else:
                st.error(
                    item.get(
                        "error",
                        "This query did not complete."
                    )
                )

# ----------------------------
# Main page
# ----------------------------

st.title("Cancer Cohort Query Assistant")

st.write(
    "Ask a question about the available cancer cohort data."
)

if active_cohort_patients(st.session_state.active_cohort) is not None:
    with st.container(border=True):
        st.markdown(
            f"**Active cohort: {len(active_cohort_patients(st.session_state.active_cohort)):,} patients**"
        )
        for step_number, step in enumerate(st.session_state.active_cohort["steps"], start=1):
            for f in step["filters"]:
                st.write(f"- Step {step_number} · {f['label']}: {f['value']}")

with st.expander("Medication query guidance", expanded=True):
    st.write(
        "When asking about medications, specify whether to include monotherapy, "
        "combination therapy, or both, along with any relevant treatment line, "
        "timing, or co-medication requirements. Review the generated SQL: "
        "the assistant may still interpret your request incorrectly."
    )


# Show the active clarification workflow, if one exists.
clarification_state = st.session_state.clarification_state

if clarification_state["pending_question"] is not None:
    if clarification_state["resolved_items"]:
        with st.container(border=True):
            st.caption("Resolved query details")

            for item in clarification_state["resolved_items"]:
                st.write(
                    f"✓ **{item['label']}:** {item['value']}"
                )

    st.warning(
        "Clarification needed: "
        f"{clarification_state['pending_question']}"
    )
    input_label = "Your clarification answer"
else:
    input_label = "Your question"


# ----------------------------
# Question input
# ----------------------------
if st.session_state.clear_question_input:
    st.session_state.question_input = ""
    st.session_state.clear_question_input = False

with st.form("question_form", clear_on_submit=False):
    user_input = st.text_input(
        input_label,
        placeholder=(
            "Example: How many patients received nivolumab?"
        ),
        key="question_input",
    )

    submit_question = st.form_submit_button("Run Query")


# ----------------------------
# Run the existing backend
# ----------------------------

if submit_question:
    if not user_input.strip():
        st.warning("Please enter a question first.")

    else:
        clarification_state = st.session_state.clarification_state

        # During clarification, the backend keeps the original request and
        # receives only the newest user answer from this page.
        display_question = (
            clarification_state["original_question"]
            if clarification_state["original_question"] is not None
            else user_input
        )

        try:
            relevant_schema = get_schema_for_question(display_question)
            task = route_task(display_question)

            output = ask_database(
                question=user_input,
                relevant_schema=relevant_schema,
                conversation_history=st.session_state.conversation_history,
                clarification_state=clarification_state,
                task=task,
                active_cohort=(
                    st.session_state.active_cohort
                    if st.session_state.build_on_cohort else None
                ),
            )

            if output["status"] == "completed":
                if not st.session_state.build_on_cohort and output.get("cohort_mode") == "refine":
                    output["cohort_mode"] = "new"
                st.session_state.cohort_summary_notice = update_active_cohort(
                    st.session_state.active_cohort, output
                )
            elif output["status"] == "execution_failed":
                st.session_state.cohort_summary_notice = (
                    "The latest query failed; the active cohort is unchanged."
                )

            st.session_state.latest_question = display_question
            st.session_state.latest_output = output

            if output["status"] != "clarification_needed":
                st.session_state.display_history.append({
                    "question": display_question,
                    "status": output["status"],
                    "interpretation": output.get(
                        "interpretation",
                        ""
                    ),
                    "query_explanation": output.get(
                        "query_explanation",
                        ""
                    ),
                    "executed_sql": output.get(
                        "executed_sql",
                        ""
                    ),
                    "result": output.get("result"),
                    "task": output.get("task"),
                    "chart_type": output.get("chart_type"),
                    "chart_title": output.get(
                        "chart_title",
                        ""
                    ),
                    "clarification_question": output.get(
                        "clarification_question",
                        ""
                    ),
                    "error": output.get(
                        "second_error",
                        ""
                    ),
                })
                st.session_state.display_history = (
                    st.session_state.display_history[-10:]
                )

            st.session_state.clear_question_input = True
            st.rerun()

        except Exception as error:
            st.error("The request could not be processed.")
            st.exception(error)


# ----------------------------
# Output area
# ----------------------------

output = st.session_state.latest_output

if output is not None:
    st.divider()

    # show the question associated with the current output
    if st.session_state.latest_question is not None:
        st.subheader("Question")
        st.write(st.session_state.latest_question)

    if output["status"] == "clarification_needed":
        st.subheader("Clarification Needed")

        if output.get("resolved_items"):
            with st.container(border=True):
                st.caption("Resolved query details")

                for item in output["resolved_items"]:
                    st.write(
                        f"✓ **{item['label']}:** {item['value']}"
                    )

        st.write(output["clarification_question"])

    elif output["status"] == "completed":
        st.success("Query completed successfully.")

        if output.get("resolved_items"):
            with st.container(border=True):
                st.caption("Applied query details")

                for item in output["resolved_items"]:
                    st.write(
                        f"✓ **{item['label']}:** {item['value']}"
                    )

        # Section 1: interpretation
        st.subheader("Interpretation")
        st.write(output["interpretation"])

        # Section 2: query explanation
        with st.expander("Query Explanation"):
            st.write(output["query_explanation"])

        # Section 3: generated SQL
        with st.expander("Generated SQL"):
            st.code(
                output["executed_sql"],
                language="sql"
            )

            if output["repaired"]:
                st.caption(
                    "The original SQL failed and was corrected once."
                )

                st.code(
                    output["original_sql"],
                    language="sql"
                )

        # Section 4: query result
        st.subheader("Query Result")

        result_df = output["result"]

        display_df = format_dates_for_display(result_df)

        st.dataframe(
            display_df,
            use_container_width=True,
        )

        # "How many of these patients ..." results are shown first; the user
        # decides whether they become the new active cohort.
        offered = (
            extract_patients(result_df) if output.get("cohort_mode") == "offer" else None
        )
        if offered is not None:
            st.info(f"{len(offered):,} patients in the active cohort match.")
            if st.button(f"Narrow active cohort to these {len(offered):,} patients"):
                applied = {**output, "cohort_mode": "refine"}
                st.session_state.cohort_summary_notice = update_active_cohort(
                    st.session_state.active_cohort, applied
                )
                st.session_state.latest_output = applied
                st.rerun()

        if output["task"] == "visualization":
            st.subheader("Visualization")

            try:
                figure = create_visualization(
                    result_df=result_df,
                    chart_type=output["chart_type"],
                    question=output["question"],
                    chart_title=output.get("chart_title", ""),
                )

                st.plotly_chart(
                    figure,
                    use_container_width=True,
                    config={"displaylogo": False},
                )

            except Exception as error:
                st.warning(
                    "The query completed, but the visualization could not be created."
                )
                st.code(str(error))
        # Direct browser download; no permanent CSV needs to be saved.
        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name=make_download_filename(
                output.get("result_title", "query-result")
            ),
            mime="text/csv",
        )
    elif output["status"] == "execution_failed":
        st.error(
            "The query failed after one correction attempt."
        )

        with st.expander("Original SQL"):
            st.code(
                output["original_sql"],
                language="sql"
            )

        with st.expander("First Error"):
            st.write(output["first_error"])

        with st.expander("Corrected SQL"):
            st.code(
                output["executed_sql"]
                or "No corrected SQL was generated.",
                language="sql"
            )

        with st.expander("Second Error"):
            st.write(output["second_error"])
