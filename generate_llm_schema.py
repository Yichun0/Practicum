from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Return a clean string for an Excel value, or an empty string.
def clean(value: object) -> str:
    if pd.isna(value):
        return "" # refill the empty cell with blank
    return " ".join(str(value).split()) # remove unecessary line break or space

# function to build the schema from the excel sheet
def build_schema(workbook_path: Path) -> str:
    tables = pd.read_excel(workbook_path, sheet_name="Tables") # get different content from the excel
    columns = pd.read_excel(workbook_path, sheet_name="columns")
    # getting the useful columns from the schema excel
    required_table_columns = {"Table", "Description"}
    required_field_columns = {
        "Table",
        "Field",
        "Field type",
        "Description",
        "Nullable",
        "Key",
    }
    # Keep table-level metadata together.  Keywords are optional so older
    # workbooks without a Keywords column continue to work.
    table_metadata = {
        clean(row["Table"]): {
            "description": clean(row["Description"]),
            "keywords": clean(row.get("Keywords", "")),
        }
        for _, row in tables.iterrows()
        if clean(row["Table"])
    }

    lines = [
        "# Multi-Cancer Dataset",
        "",
        "PatientID links patient-level records across tables unless a table's "
        "documentation states otherwise.",
        "",
    ]

    documented_tables = []
    # connect the columns to their own table
    for table_name, group in columns.groupby("Table", sort=False):
        table_name = clean(table_name)
        documented_tables.append(table_name)
        # find the table description and append to lines
        lines.append(f"## Table: {table_name}")
        metadata = table_metadata.get(table_name, {})
        description = metadata.get("description", "")
        keywords = metadata.get("keywords", "")
        if description:
            lines.append(f"Purpose: {description}")
        if keywords:
            lines.append(f"Keywords: {keywords}")
        lines.append("Columns:")
        # go through each columns  belongs to this table
        for _, row in group.iterrows():
            field = clean(row["Field"])
            field_type = clean(row["Field type"])
            description = clean(row["Description"])
            nullable = clean(row["Nullable"])
            key = clean(row["Key"])
            coding = clean(row.get("Coding Schema (for selected fields)", ""))
            example = clean(row.get("Example", ""))

            attributes = [f"type={field_type}", f"nullable={nullable}"]
            if key:
                attributes.append(f"key={key}")
            # example: PatientID (type=String; nullable=No; key=Primary Key): Patient identifier

            # managing coding schema for the column if any
            lines.append(f"- {field} ({'; '.join(attributes)}): {description}")
            if coding:
                lines.append(f"  Allowed/coded values: {coding}")
            if example:
                lines.append(f"  Example: {example}")

        lines.append("")
    # tables in the table file but doesn't have any associated column documented 
    # Manifest
    undocumented = [
        name for name in table_metadata if name not in set(documented_tables)
    ]
    if undocumented:
        lines.append("## Tables without documented columns")
        for table_name in undocumented:
            metadata = table_metadata[table_name]
            entry = f"- {table_name}: {metadata['description']}"
            if metadata["keywords"]:
                entry += f" Keywords: {metadata['keywords']}"
            lines.append(entry)
        lines.append("")
    # combine everything into a one string
    return "\n".join(lines)

def build_table_catalog(connection) -> str:
    """
    Build an LLM-readable catalog from every non-system DuckDB schema
    currently available in the connected database.
    """

    loaded_tables = connection.execute("""
        SELECT
            table_schema,
            table_name
        FROM information_schema.tables
        WHERE table_schema NOT IN (
            'information_schema',
            'pg_catalog'
        )
        ORDER BY table_schema, table_name
    """).df()

    if loaded_tables.empty:
        return "# Dataset Table Catalog\n\nNo dataset tables were found."

    lines = [
        "# Dataset Table Catalog",
        "",
        "Each dataset is a separate DuckDB schema.",
        'Reference tables as: "dataset_schema"."TableName"',
        "",
        "Available dataset schemas:",
        ", ".join(
            sorted(loaded_tables["table_schema"].unique())
        ),
        "",
    ]

    for table_name, group in loaded_tables.groupby(
        "table_name",
        sort=True
    ):
        available_datasets = sorted(
            group["table_schema"].tolist()
        )

        lines.append(f"TABLE: {table_name}")
        lines.append(
            f"AVAILABLE IN DATASETS: {', '.join(available_datasets)}"
        )

        valid_references = [
            f'"{dataset}"."{table_name}"'
            for dataset in available_datasets
        ]

        lines.append(
            f"VALID REFERENCES: {', '.join(valid_references)}"
        )
        lines.append("")

    return "\n".join(lines)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the Head & Neck Excel data dictionary to LLM-ready text."
    )
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    schema_text = build_schema(args.workbook)
    args.output.write_text(schema_text, encoding="utf-8")
    print(f"Created {args.output} ({len(schema_text):,} characters)")


if __name__ == "__main__":
    main()
