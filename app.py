from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from html import escape
from typing import Any, Iterable

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network


st.set_page_config(
    page_title="JSON-LD Graph Auditor",
    page_icon="🕸️",
    layout="wide",
)

st.title("JSON-LD Graph Auditor")
st.caption(
    "Upload multiple JSON or JSON-LD files, merge entity references across them, "
    "inspect the graph, and surface broken relationships."
)


@dataclass(frozen=True)
class NodeDefinition:
    entity_id: str
    types: tuple[str, ...]
    source_file: str
    json_path: str
    properties: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class EdgeReference:
    source_id: str
    property_name: str
    target_id: str
    source_file: str
    json_path: str


PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_-]+\]")


def normalise_types(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(sorted(str(v) for v in value if isinstance(v, str)))
    return ()


def flatten_scalar_properties(obj: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    props: list[tuple[str, str]] = []

    for key, value in obj.items():
        if key in {"@id", "@type", "@context", "@graph"}:
            continue

        if isinstance(value, (str, int, float, bool)) or value is None:
            props.append(
                (
                    key,
                    json.dumps(
                        value,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                )
            )

    return tuple(sorted(props))


def iter_objects(
    value: Any,
    path: str = "$",
) -> Iterable[tuple[Any, str]]:
    yield value, path

    if isinstance(value, dict):
        for key, child in value.items():
            yield from iter_objects(
                child,
                f"{path}.{key}",
            )

    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_objects(
                child,
                f"{path}[{index}]",
            )


def is_pure_reference(obj: dict[str, Any]) -> bool:
    return (
        set(obj.keys()) == {"@id"}
        and isinstance(obj.get("@id"), str)
    )


def is_entity_definition(obj: dict[str, Any]) -> bool:
    return (
        isinstance(obj.get("@id"), str)
        and bool(set(obj.keys()) - {"@id"})
    )


def placeholder_pattern(template_id: str) -> re.Pattern[str]:
    escaped = re.escape(template_id)
    escaped = re.sub(
        r"\\\[[A-Z0-9_\-]+\\\]",
        r"[^/#?]+",
        escaped,
    )
    return re.compile(f"^{escaped}$")


def ids_compatible_by_template(
    reference_id: str,
    defined_ids: Iterable[str],
) -> bool:
    defined_ids = list(defined_ids)

    if PLACEHOLDER_RE.search(reference_id):
        ref_pattern = placeholder_pattern(reference_id)
        return any(
            ref_pattern.match(candidate)
            for candidate in defined_ids
        )

    for candidate in defined_ids:
        if PLACEHOLDER_RE.search(candidate):
            if placeholder_pattern(candidate).match(reference_id):
                return True

    return False


def split_fragment(entity_id: str) -> tuple[str, str]:
    if "#" not in entity_id:
        return entity_id, ""

    base, fragment = entity_id.rsplit("#", 1)
    return base, fragment


def find_fragment_collisions(
    definitions_by_id: dict[str, list[NodeDefinition]],
    references: list[EdgeReference],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    structural_fragments = {
        "webpage",
        "breadcrumb",
        "website",
        "organization",
        "logo",
    }

    ids_by_base: dict[str, set[str]] = defaultdict(set)

    for entity_id in definitions_by_id:
        base, fragment = split_fragment(entity_id)
        if fragment:
            ids_by_base[base].add(fragment)

    for ref in references:
        for entity_id in (ref.source_id, ref.target_id):
            base, fragment = split_fragment(entity_id)
            if fragment:
                ids_by_base[base].add(fragment)

    for base, fragments in ids_by_base.items():
        entity_fragments = sorted(
            fragment
            for fragment in fragments
            if fragment.lower() not in structural_fragments
        )

        if len(entity_fragments) <= 1:
            continue

        issues.append(
            {
                "severity": "Warning",
                "file": "",
                "node": base,
                "relationship": "",
                "target": "",
                "issue": (
                    "Possible fragment collision: same page URL uses "
                    "multiple entity fragments: "
                    + ", ".join(
                        f"#{fragment}"
                        for fragment in entity_fragments
                    )
                ),
                "path": "",
            }
        )

    return issues


def parse_uploaded_files(uploaded_files):
    parsed_documents: list[tuple[str, Any]] = []
    syntax_issues: list[dict[str, Any]] = []

    for uploaded_file in uploaded_files:
        try:
            raw = uploaded_file.getvalue().decode("utf-8-sig")
            parsed_documents.append(
                (
                    uploaded_file.name,
                    json.loads(raw),
                )
            )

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


def find_definitions(
    document: Any,
    source_file: str,
) -> list[NodeDefinition]:
    definitions: list[NodeDefinition] = []

    for value, path in iter_objects(document):
        if (
            not isinstance(value, dict)
            or not is_entity_definition(value)
        ):
            continue

        definitions.append(
            NodeDefinition(
                entity_id=value["@id"],
                types=normalise_types(
                    value.get("@type")
                ),
                source_file=source_file,
                json_path=path,
                properties=flatten_scalar_properties(value),
            )
        )

    return definitions


def walk_relationships(
    value: Any,
    *,
    source_id: str | None,
    source_file: str,
    path: str = "$",
    current_property: str = "",
) -> list[EdgeReference]:
    edges: list[EdgeReference] = []

    if isinstance(value, dict):
        candidate_id = value.get("@id")
        object_is_definition = is_entity_definition(value)

        if (
            isinstance(candidate_id, str)
            and source_id is not None
            and candidate_id != source_id
            and current_property
        ):
            edges.append(
                EdgeReference(
                    source_id=source_id,
                    property_name=current_property,
                    target_id=candidate_id,
                    source_file=source_file,
                    json_path=path,
                )
            )

        if is_pure_reference(value):
            return edges

        local_source_id = (
            candidate_id
            if object_is_definition
            else source_id
        )

        for key, child in value.items():
            if key in {"@id", "@context"}:
                continue

            edges.extend(
                walk_relationships(
                    child,
                    source_id=local_source_id,
                    source_file=source_file,
                    path=f"{path}.{key}",
                    current_property=key,
                )
            )

    elif isinstance(value, list):
        for index, child in enumerate(value):
            edges.extend(
                walk_relationships(
                    child,
                    source_id=source_id,
                    source_file=source_file,
                    path=f"{path}[{index}]",
                    current_property=current_property,
                )
            )

    return edges


def definitions_compatible(
    defs: list[NodeDefinition],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    type_sets = [
        set(d.types)
        for d in defs
        if d.types
    ]

    if type_sets:
        union = set().union(*type_sets)
        intersection = set(type_sets[0])

        for type_set in type_sets[1:]:
            intersection &= type_set

        if (
            len(type_sets) > 1
            and not intersection
            and len(union) > 1
        ):
            reasons.append(
                "conflicting @type definitions: "
                + " | ".join(
                    ", ".join(sorted(type_set))
                    for type_set in type_sets
                )
            )

    scalar_values: dict[str, set[str]] = defaultdict(set)

    for definition in defs:
        for key, value in definition.properties:
            scalar_values[key].add(value)

    conflicts = {
        key: values
        for key, values in scalar_values.items()
        if len(values) > 1
    }

    for key, values in conflicts.items():
        reasons.append(
            f"conflicting scalar property '{key}': "
            + " | ".join(sorted(values))
        )

    return len(reasons) == 0, reasons


def build_audit(parsed_documents):
    definitions: list[NodeDefinition] = []
    references: list[EdgeReference] = []

    for source_file, document in parsed_documents:
        definitions.extend(
            find_definitions(
                document,
                source_file,
            )
        )

        references.extend(
            walk_relationships(
                document,
                source_id=None,
                source_file=source_file,
            )
        )

    definitions_by_id: dict[str, list[NodeDefinition]] = defaultdict(list)

    for definition in definitions:
        definitions_by_id[
            definition.entity_id
        ].append(definition)

    defined_ids = set(definitions_by_id.keys())
    issues: list[dict[str, Any]] = []

    for ref in references:
        if ref.target_id in defined_ids:
            continue

        if ids_compatible_by_template(
            ref.target_id,
            defined_ids,
        ):
            continue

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

        compatible, reasons = definitions_compatible(defs)

        if compatible:
            continue

        issues.append(
            {
                "severity": "Warning",
                "file": ", ".join(
                    sorted(
                        {
                            definition.source_file
                            for definition in defs
                        }
                    )
                ),
                "node": entity_id,
                "relationship": "",
                "target": "",
                "issue": (
                    "Conflicting definitions for the same @id: "
                    + "; ".join(reasons)
                ),
                "path": "",
            }
        )

    issues.extend(
        find_fragment_collisions(
            definitions_by_id,
            references,
        )
    )

    graph = nx.DiGraph()

    for entity_id in defined_ids:
        graph.add_node(entity_id)

    for ref in references:
        if ref.source_id and ref.target_id:
            graph.add_edge(
                ref.source_id,
                ref.target_id,
            )

    if graph.number_of_nodes() > 0:
        weak_components = list(
            nx.weakly_connected_components(graph)
        )

        if len(weak_components) > 1:
            sorted_components = sorted(
                weak_components,
                key=len,
                reverse=True,
            )

            main_component = sorted_components[0]

            for component in sorted_components[1:]:
                if len(component) <= 1:
                    continue

                issues.append(
                    {
                        "severity": "Info",
                        "file": "",
                        "node": ", ".join(sorted(component)),
                        "relationship": "",
                        "target": "",
                        "issue": (
                            f"Disconnected graph component with "
                            f"{len(component)} nodes "
                            f"(main component has "
                            f"{len(main_component)} nodes)"
                        ),
                        "path": "",
                    }
                )

    return (
        definitions,
        references,
        issues,
        definitions_by_id,
    )


def definitions_dataframe(
    definitions,
    references,
):
    incoming = defaultdict(int)
    outgoing = defaultdict(int)

    for ref in references:
        outgoing[ref.source_id] += 1
        incoming[ref.target_id] += 1

    rows = [
        {
            "@id": definition.entity_id,
            "@type": ", ".join(definition.types),
            "file": definition.source_file,
            "path": definition.json_path,
            "incoming": incoming[definition.entity_id],
            "outgoing": outgoing[definition.entity_id],
        }
        for definition in definitions
    ]

    return pd.DataFrame(
        rows,
        columns=[
            "@id",
            "@type",
            "file",
            "path",
            "incoming",
            "outgoing",
        ],
    )


def issues_dataframe(
    syntax_issues,
    audit_issues,
):
    columns = [
        "severity",
        "file",
        "node",
        "relationship",
        "target",
        "issue",
        "path",
    ]

    df = pd.DataFrame(
        syntax_issues + audit_issues,
        columns=columns,
    )

    if df.empty:
        return df

    order = pd.CategoricalDtype(
        ["Error", "Warning", "Info"],
        ordered=True,
    )

    df["severity"] = df["severity"].astype(order)

    return df.sort_values(
        ["severity", "file"],
        kind="stable",
    )


def shorten_id(
    entity_id: str,
    max_len: int = 52,
) -> str:
    if len(entity_id) <= max_len:
        return entity_id

    return f"…{entity_id[-(max_len - 1):]}"


def build_pyvis_html(
    definitions_by_id,
    references,
    audit_issues,
) -> str:
    graph = nx.MultiDiGraph()
    defined_ids = set(definitions_by_id.keys())

    warning_nodes: set[str] = set()

    for issue in audit_issues:
        if issue.get("severity") != "Warning":
            continue

        node_value = issue.get("node", "")

        # Fragment collision warnings use the page base URL as the issue node.
        if issue.get("issue", "").startswith("Possible fragment collision"):
            base = node_value
            for entity_id in defined_ids:
                entity_base, _ = split_fragment(entity_id)
                if entity_base == base:
                    warning_nodes.add(entity_id)
            continue

        # Conflicting-definition warnings identify the entity directly.
        if node_value in defined_ids:
            warning_nodes.add(node_value)

    for entity_id, defs in definitions_by_id.items():
        type_labels = sorted(
            {
                entity_type
                for definition in defs
                for entity_type in definition.types
                if entity_type
            }
        )

        graph.add_node(
            entity_id,
            label=shorten_id(entity_id),
            title="<br>".join(
                [
                    f"<b>{escape(entity_id)}</b>",
                    f"Type: {escape(', '.join(type_labels) or 'Unknown')}",
                    (
                        "Defined in: "
                        + escape(
                            ", ".join(
                                sorted(
                                    {
                                        definition.source_file
                                        for definition in defs
                                    }
                                )
                            )
                        )
                    ),
                ]
            ),
            status=(
                "warning"
                if entity_id in warning_nodes
                else "defined"
            ),
        )

    for ref in references:
        if ref.source_id not in graph:
            graph.add_node(
                ref.source_id,
                label=shorten_id(ref.source_id),
                title=escape(ref.source_id),
                status="implicit",
            )

        target_is_defined = (
            ref.target_id in defined_ids
        )

        target_is_template_match = (
            not target_is_defined
            and ids_compatible_by_template(
                ref.target_id,
                defined_ids,
            )
        )

        if ref.target_id not in graph:
            graph.add_node(
                ref.target_id,
                label=shorten_id(ref.target_id),
                title=(
                    f"<b>Undefined target</b><br>{escape(ref.target_id)}"
                    if not target_is_template_match
                    else (
                        "<b>Template-resolvable target</b><br>"
                        + escape(ref.target_id)
                    )
                ),
                status=(
                    "broken"
                    if not target_is_defined
                    and not target_is_template_match
                    else "template"
                ),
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
            broken=(
                not target_is_defined
                and not target_is_template_match
            ),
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
        status = node.pop(
            "status",
            "defined",
        )

        node["shape"] = "box"
        node["margin"] = 10

        if status == "broken":
            node["color"] = "#f8d7da"
            node["borderWidth"] = 3

        elif status == "warning":
            node["color"] = "#fed7aa"
            node["borderWidth"] = 3

        elif status == "template":
            node["color"] = "#e9d5ff"

        elif status == "implicit":
            node["color"] = "#fff3cd"

        else:
            node["color"] = "#dbeafe"

    for edge in net.edges:
        is_broken = edge.pop(
            "broken",
            False,
        )

        edge["arrows"] = "to"
        edge["font"] = {
            "align": "middle",
            "size": 11,
        }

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
            "stabilization": {
              "iterations": 250
            }
          }
        }
        """
    )

    return net.generate_html(
        notebook=False
    )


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
    st.info(
        "Drop in two or more JSON-LD files to start the audit."
    )
    st.stop()


parsed_documents, syntax_issues = parse_uploaded_files(
    uploaded_files
)

(
    definitions,
    references,
    audit_issues,
    definitions_by_id,
) = build_audit(parsed_documents)

issues_df = issues_dataframe(
    syntax_issues,
    audit_issues,
)

entities_df = definitions_dataframe(
    definitions,
    references,
)


metric_cols = st.columns(4)

metric_cols[0].metric(
    "Files",
    len(uploaded_files),
)

metric_cols[1].metric(
    "Parsed",
    len(parsed_documents),
)

metric_cols[2].metric(
    "Entities",
    len(definitions_by_id),
)

metric_cols[3].metric(
    "Issues",
    len(issues_df),
)


graph_tab, issues_tab, entities_tab, relationships_tab = st.tabs(
    [
        "Graph",
        "Issues",
        "Entities",
        "Relationships",
    ]
)


with graph_tab:
    if not definitions_by_id and not references:
        st.warning(
            "No @id entities or references were found in the parsed files."
        )

    else:
        st.caption(
            "Blue = defined entity · Red = broken reference · "
            "Orange = warning-related entity · "
            "Purple = template-placeholder match · "
            "Yellow = implicit source node"
        )

        components.html(
            build_pyvis_html(
                definitions_by_id,
                references,
                audit_issues,
            ),
            height=790,
            scrolling=True,
        )


with issues_tab:
    if issues_df.empty:
        st.success(
            "No syntax errors, broken exact references, "
            "conflicting definitions, fragment collisions, "
            "or disconnected multi-node components found."
        )

    else:
        severity_filter = st.multiselect(
            "Severity",
            options=[
                "Error",
                "Warning",
                "Info",
            ],
            default=[
                "Error",
                "Warning",
                "Info",
            ],
        )

        filtered = issues_df[
            issues_df["severity"]
            .astype(str)
            .isin(severity_filter)
        ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download issues CSV",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="jsonld_graph_issues.csv",
            mime="text/csv",
        )


with entities_tab:
    search_term = st.text_input(
        "Search entities",
        placeholder="@id, type, or file",
    )

    filtered_entities = entities_df.copy()

    if (
        search_term
        and not filtered_entities.empty
    ):
        mask = filtered_entities.astype(str).apply(
            lambda column: column.str.contains(
                search_term,
                case=False,
                na=False,
                regex=False,
            )
        ).any(axis=1)

        filtered_entities = filtered_entities[
            mask
        ]

    st.dataframe(
        filtered_entities,
        use_container_width=True,
        hide_index=True,
    )


with relationships_tab:
    defined_ids = set(
        definitions_by_id.keys()
    )

    relationships_df = pd.DataFrame(
        [
            {
                "source": ref.source_id,
                "relationship": ref.property_name,
                "target": ref.target_id,
                "target_status": (
                    "Defined"
                    if ref.target_id in defined_ids
                    else (
                        "Template match"
                        if ids_compatible_by_template(
                            ref.target_id,
                            defined_ids,
                        )
                        else "Undefined"
                    )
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
        st.info(
            "No @id relationships found."
        )

    else:
        status_filter = st.multiselect(
            "Target status",
            options=[
                "Defined",
                "Template match",
                "Undefined",
            ],
            default=[
                "Defined",
                "Template match",
                "Undefined",
            ],
        )

        filtered_relationships = relationships_df[
            relationships_df["target_status"]
            .isin(status_filter)
        ]

        st.dataframe(
            filtered_relationships,
            use_container_width=True,
            hide_index=True,
        )


st.divider()

st.caption(
    "Checks: JSON syntax, exact broken @id targets, "
    "placeholder-aware template matching, conflicting repeated definitions, "
    "same-page fragment collisions, cross-file relationship resolution, "
    "and disconnected multi-node graph components."
)
