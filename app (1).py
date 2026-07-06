from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from html import escape
from typing import Any, Iterable

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network


st.set_page_config(page_title="JSON-LD Graph Auditor", page_icon="🕸️", layout="wide")
st.title("JSON-LD Graph Auditor")
st.caption(
    "Upload multiple JSON or JSON-LD files, merge their entity references, "
    "inspect the graph, and surface broken relationships."
)


@dataclass(frozen=True)
class NodeDefinition:
    entity_id: str
    types: tuple[str, ...]
    source_file: str
    json_path: str


@dataclass(frozen=True)
class EdgeReference:
    source_id: str
    property_name: str
    target_id: str
    source_file: str
    json_path: str


def normalise_types(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(str(v) for v in value if isinstance(v, (str, int, float)))
    return ()


def iter_objects(value: Any, path: str = "$") -> Iterable[tuple[Any, str]]:
    yield value, path
    if isinstance(value, dict):
        for key, child in value.items():
            yield from iter_objects(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_objects(child, f"{path}[{index}]")


def find_defined_entities(document: Any, source_file: str) -> list[NodeDefinition]:
    definitions: list[NodeDefinition] = []
    for value, path in iter_objects(document):
        if not isinstance(value, dict):
            continue
        entity_id = value.get("@id")
        if not isinstance(entity_id, str):
            continue
        if not (set(value.keys()) - {"@id"}):
            continue
        definitions.append(
            NodeDefinition(
                entity_id=entity_id,
                types=normalise_types(value.get("@type")),
                source_file=source_file,
                json_path=path,
            )
        )
    return definitions


def walk_references(
    value: Any,
    *,
    source_id: str | None,
    source_file: str,
    path: str = "$",
    current_property: str = "",
) -> list[EdgeReference]:
    references: list[EdgeReference] = []

    if isinstance(value, dict):
        local_source_id = source_id
        candidate_id = value.get("@id")

        if isinstance(candidate_id, str) and len(value.keys() - {"@id"}) > 0:
            local_source_id = candidate_id

        if (
            isinstance(candidate_id, str)
            and set(value.keys()) == {"@id"}
            and local_source_id is not None
        ):
            references.append(
                EdgeReference(
                    source_id=local_source_id,
                    property_name=current_property or "(reference)",
                    target_id=candidate_id,
                    source_file=source_file,
                    json_path=path,
                )
            )
            return references

        for key, child in value.items():
            if key == "@id":
                continue
            references.extend(
                walk_references(
                    child,
                    source_id=local_source_id,
                    source_file=source_file,
                    path=f"{path}.{key}",
                    current_property=key,
                )
            )

    elif isinstance(value, list):
        for index, child in enumerate(value):
            references.extend(
                walk_references(
                    child,
                    source_id=source_id,
                    source_file=source_file,
                    path=f"{path}[{index}]",
                    current_property=current_property,
                )
            )

    return references


def parse_uploaded_files(uploaded_files):
    parsed_documents = []
    syntax_issues = []

    for uploaded_file in uploaded_files:
        try:
            raw = uploaded_file.getvalue().decode("utf-8-sig")
            parsed_documents.append((uploaded_file.name, json.loads(raw)))
        except UnicodeDecodeError as exc:
            syntax_issues.append(
                {
                    "severity": "Error",
                    "file": uploaded_file.name,
                    "node": "",
                    "relationship": "",
                    "target": "",
                    "issue": f"Encoding error: {exc}",
                    "path": "",
                }
            )
        except json.JSONDecodeError as exc:
            syntax_issues.append(
                {
                    "severity": "Error",
                    "file": uploaded_file.name,
                    "node": "",
                    "relationship": "",
                    "target": "",
                    "issue": (
                        f"JSON syntax error at line {exc.lineno}, "
                        f"column {exc.colno}: {exc.msg}"
                    ),
                    "path": f"line {exc.lineno}, column {exc.colno}",
                }
            )

    return parsed_documents, syntax_issues


def build_audit(parsed_documents):
    definitions: list[NodeDefinition] = []
    references: list[EdgeReference] = []

    for source_file, document in parsed_documents:
        definitions.extend(find_defined_entities(document, source_file))
        references.extend(
            walk_references(document, source_id=None, source_file=source_file)
        )

    definitions_by_id = defaultdict(list)
    for definition in definitions:
        definitions_by_id[definition.entity_id].append(definition)

    issues = []

    for ref in references:
        if ref.target_id not in definitions_by_id:
            issues.append(
                {
                    "severity": "Error",
                    "file": ref.source_file,
                    "node": ref.source_id,
                    "relationship": ref.property_name,
                    "target": ref.target_id,
                    "issue": "Referenced @id is not defined in the uploaded files",
                    "path": ref.json_path,
                }
            )

    for entity_id, defs in definitions_by_id.items():
        if len(defs) <= 1:
            continue

        type_sets = {definition.types for definition in defs}
        source_summary = ", ".join(
            f"{definition.source_file} ({definition.json_path})"
            for definition in defs
        )

        issues.append(
            {
                "severity": "Warning" if len(type_sets) > 1 else "Info",
                "file": ", ".join(sorted({d.source_file for d in defs})),
                "node": entity_id,
                "relationship": "",
                "target": "",
                "issue": (
                    "Same @id is defined multiple times with conflicting @type values: "
                    if len(type_sets) > 1
                    else "Same @id is defined multiple times: "
                )
                + source_summary,
                "path": "",
            }
        )

    incoming = defaultdict(int)
    outgoing = defaultdict(int)

    for ref in references:
        outgoing[ref.source_id] += 1
        incoming[ref.target_id] += 1

    for entity_id, defs in definitions_by_id.items():
        if incoming[entity_id] == 0 and outgoing[entity_id] == 0:
            issues.append(
                {
                    "severity": "Info",
                    "file": ", ".join(sorted({d.source_file for d in defs})),
                    "node": entity_id,
                    "relationship": "",
                    "target": "",
                    "issue": "Entity is isolated: no incoming or outgoing @id relationships",
                    "path": defs[0].json_path,
                }
            )

    return definitions, references, issues, definitions_by_id


def definitions_dataframe(definitions, references):
    incoming = defaultdict(int)
    outgoing = defaultdict(int)

    for ref in references:
        outgoing[ref.source_id] += 1
        incoming[ref.target_id] += 1

    rows = [
        {
            "@id": d.entity_id,
            "@type": ", ".join(d.types),
            "file": d.source_file,
            "path": d.json_path,
            "incoming": incoming[d.entity_id],
            "outgoing": outgoing[d.entity_id],
        }
        for d in definitions
    ]

    return pd.DataFrame(
        rows,
        columns=["@id", "@type", "file", "path", "incoming", "outgoing"],
    )


def issues_dataframe(syntax_issues, audit_issues):
    columns = [
        "severity",
        "file",
        "node",
        "relationship",
        "target",
        "issue",
        "path",
    ]
    df = pd.DataFrame(syntax_issues + audit_issues, columns=columns)

    if df.empty:
        return df

    order = pd.CategoricalDtype(["Error", "Warning", "Info"], ordered=True)
    df["severity"] = df["severity"].astype(order)
    return df.sort_values(["severity", "file"], kind="stable")


def shorten_id(entity_id: str, max_len: int = 52) -> str:
    return entity_id if len(entity_id) <= max_len else f"…{entity_id[-(max_len - 1):]}"


def build_pyvis_html(definitions_by_id, references) -> str:
    graph = nx.DiGraph()

    for entity_id, defs in definitions_by_id.items():
        type_labels = sorted(
            {t for definition in defs for t in definition.types if t}
        )
        graph.add_node(
            entity_id,
            label=shorten_id(entity_id),
            title="<br>".join(
                [
                    f"<b>{escape(entity_id)}</b>",
                    f"Type: {escape(', '.join(type_labels) or 'Unknown')}",
                    f"Defined in: {escape(', '.join(sorted({d.source_file for d in defs})))}",
                ]
            ),
            status="defined",
        )

    for ref in references:
        if ref.source_id not in graph:
            graph.add_node(
                ref.source_id,
                label=shorten_id(ref.source_id),
                title=escape(ref.source_id),
                status="implicit",
            )

        if ref.target_id not in graph:
            graph.add_node(
                ref.target_id,
                label=shorten_id(ref.target_id),
                title=f"<b>Undefined target</b><br>{escape(ref.target_id)}",
                status="broken",
            )

        graph.add_edge(
            ref.source_id,
            ref.target_id,
            label=ref.property_name,
            title=(
                f"{escape(ref.property_name)}<br>"
                f"{escape(ref.source_file)}<br>"
                f"{escape(ref.json_path)}"
            ),
            broken=ref.target_id not in definitions_by_id,
        )

    net = Network(
        height="760px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#222222",
        cdn_resources="in_line",
    )
    net.from_nx(graph)

    for node in net.nodes:
        status = node.pop("status", "defined")
        node["shape"] = "box"
        node["margin"] = 10

        if status == "broken":
            node["color"] = "#f8d7da"
            node["borderWidth"] = 3
        elif status == "implicit":
            node["color"] = "#fff3cd"
        else:
            node["color"] = "#dbeafe"

    for edge in net.edges:
        is_broken = edge.pop("broken", False)
        edge["arrows"] = "to"
        edge["font"] = {"align": "middle", "size": 11}
        if is_broken:
            edge["color"] = "#dc2626"
            edge["width"] = 3

    net.set_options(
        """
        {
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "keyboard": true
          },
          "physics": {
            "enabled": true,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
              "gravitationalConstant": -60,
              "springLength": 180,
              "springConstant": 0.04
            },
            "stabilization": {"iterations": 250}
          }
        }
        """
    )

    return net.generate_html(notebook=False)


uploaded_files = st.file_uploader(
    "Upload JSON or JSON-LD files",
    type=["json", "jsonld"],
    accept_multiple_files=True,
    help=(
        "Each file is parsed independently, then all @id relationships "
        "are resolved across the uploaded set."
    ),
)

if not uploaded_files:
    st.info("Drop in two or more JSON-LD files to start the audit.")
    st.stop()

parsed_documents, syntax_issues = parse_uploaded_files(uploaded_files)
definitions, references, audit_issues, definitions_by_id = build_audit(
    parsed_documents
)

issues_df = issues_dataframe(syntax_issues, audit_issues)
entities_df = definitions_dataframe(definitions, references)

metric_cols = st.columns(4)
metric_cols[0].metric("Files", len(uploaded_files))
metric_cols[1].metric("Parsed", len(parsed_documents))
metric_cols[2].metric("Entities", len(definitions_by_id))
metric_cols[3].metric("Issues", len(issues_df))

graph_tab, issues_tab, entities_tab, relationships_tab = st.tabs(
    ["Graph", "Issues", "Entities", "Relationships"]
)

with graph_tab:
    if not definitions_by_id and not references:
        st.warning("No @id entities or references were found in the parsed files.")
    else:
        st.caption(
            "Blue nodes are defined entities. Red nodes are referenced but undefined. "
            "Yellow nodes are implicit source IDs discovered while traversing nested objects."
        )
        components.html(
            build_pyvis_html(definitions_by_id, references),
            height=790,
            scrolling=True,
        )

with issues_tab:
    if issues_df.empty:
        st.success(
            "No syntax, broken-reference, duplicate-definition, "
            "or orphan-node issues found."
        )
    else:
        severity_filter = st.multiselect(
            "Severity",
            options=["Error", "Warning", "Info"],
            default=["Error", "Warning", "Info"],
        )
        filtered = issues_df[
            issues_df["severity"].astype(str).isin(severity_filter)
        ]
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.download_button(
            "Download issues CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="jsonld_graph_issues.csv",
            mime="text/csv",
        )

with entities_tab:
    search_term = st.text_input("Search entities", placeholder="@id, type, or file")
    filtered_entities = entities_df.copy()

    if search_term and not filtered_entities.empty:
        mask = filtered_entities.astype(str).apply(
            lambda column: column.str.contains(
                search_term, case=False, na=False, regex=False
            )
        ).any(axis=1)
        filtered_entities = filtered_entities[mask]

    st.dataframe(filtered_entities, use_container_width=True, hide_index=True)

with relationships_tab:
    relationships_df = pd.DataFrame(
        [
            {
                "source": ref.source_id,
                "relationship": ref.property_name,
                "target": ref.target_id,
                "target_status": (
                    "Defined" if ref.target_id in definitions_by_id else "Undefined"
                ),
                "file": ref.source_file,
                "path": ref.json_path,
            }
            for ref in references
        ],
        columns=[
            "source",
            "relationship",
            "target",
            "target_status",
            "file",
            "path",
        ],
    )

    if relationships_df.empty:
        st.info("No @id relationships found.")
    else:
        status_filter = st.multiselect(
            "Target status",
            options=["Defined", "Undefined"],
            default=["Defined", "Undefined"],
        )
        filtered_relationships = relationships_df[
            relationships_df["target_status"].isin(status_filter)
        ]
        st.dataframe(
            filtered_relationships,
            use_container_width=True,
            hide_index=True,
        )

st.divider()
st.caption(
    "Current checks: JSON syntax, undefined @id targets, duplicate/conflicting "
    "entity definitions, isolated entities, and cross-file relationship resolution."
)
