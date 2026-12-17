import argparse
import json
from datetime import datetime
from pathlib import Path


def _load_reportlab():
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfbase import pdfmetrics
        from reportlab.platypus import (
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise RuntimeError(
            "reportlab is required for PDF report generation. Install it with: "
            "python -m pip install reportlab"
        ) from exc

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return {
        "colors": colors,
        "TA_CENTER": TA_CENTER,
        "A4": A4,
        "ParagraphStyle": ParagraphStyle,
        "getSampleStyleSheet": getSampleStyleSheet,
        "mm": mm,
        "Paragraph": Paragraph,
        "SimpleDocTemplate": SimpleDocTemplate,
        "Spacer": Spacer,
        "Table": Table,
        "TableStyle": TableStyle,
        "PageBreak": PageBreak,
    }


def _text(value, default=""):
    if value is None:
        return default
    return str(value)


def _shorten(value, limit=900):
    text = " ".join(_text(value).split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _entity_name(entity):
    if not isinstance(entity, dict):
        return _text(entity)
    label = entity.get("label")
    name = entity.get("name", "")
    if label:
        return f"{name} ({label})"
    return _text(name)


def _source_line(item):
    provenance = item.get("provenance") or {}
    best_match = item.get("best_pdf_match") or {}
    llm = item.get("llm_source_verification") or {}

    parts = []
    source_pdf = (
        best_match.get("source_pdf")
        or provenance.get("source_pdf")
        or provenance.get("source_file")
        or provenance.get("paper_title")
    )
    if source_pdf:
        parts.append(f"source: {source_pdf}")

    page = best_match.get("page") or provenance.get("page")
    if page:
        parts.append(f"page: {page}")

    score = best_match.get("score")
    if score is not None:
        parts.append(f"match score: {score}")

    if llm:
        confidence = llm.get("confidence")
        supports = llm.get("supports_relation")
        if confidence:
            parts.append(f"LLM confidence: {confidence}")
        if supports is not None:
            parts.append(f"supports relation: {supports}")

    return "; ".join(parts) if parts else "No source provenance available."


def _build_styles(rl):
    styles = rl["getSampleStyleSheet"]()
    base_font = "STSong-Light"
    styles["Normal"].fontName = base_font
    styles["Normal"].fontSize = 9
    styles["Normal"].leading = 12
    styles["Title"].fontName = base_font
    styles["Title"].fontSize = 18
    styles["Title"].leading = 22
    styles["Heading1"].fontName = base_font
    styles["Heading1"].fontSize = 13
    styles["Heading1"].leading = 16
    styles["Heading2"].fontName = base_font
    styles["Heading2"].fontSize = 11
    styles["Heading2"].leading = 14

    styles.add(
        rl["ParagraphStyle"](
            "Small",
            parent=styles["Normal"],
            fontName=base_font,
            fontSize=8,
            leading=10,
        )
    )
    styles.add(
        rl["ParagraphStyle"](
            "Caption",
            parent=styles["Small"],
            fontName=base_font,
            textColor=rl["colors"].HexColor("#4B5563"),
            alignment=rl["TA_CENTER"],
        )
    )
    return styles


def _paragraph(rl, styles, text, style="Normal"):
    escaped = (
        _text(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return rl["Paragraph"](escaped, styles[style])


def _summary_table(rl, styles, summary):
    rows = [[
        _paragraph(rl, styles, "Direction", "Small"),
        _paragraph(rl, styles, "Related Entity", "Small"),
        _paragraph(rl, styles, "Relationship", "Small"),
        _paragraph(rl, styles, "Evidence", "Small"),
    ]]

    for row in summary:
        rows.append(
            [
                _paragraph(rl, styles, row.get("direction", ""), "Small"),
                _paragraph(rl, styles, _entity_name(row.get("other_entity", {})), "Small"),
                _paragraph(rl, styles, row.get("relationship", ""), "Small"),
                _paragraph(rl, styles, row.get("evidence_count", ""), "Small"),
            ]
        )

    table = rl["Table"](rows, colWidths=[28 * rl["mm"], 65 * rl["mm"], 52 * rl["mm"], 22 * rl["mm"]])
    table.setStyle(
        rl["TableStyle"](
            [
                ("BACKGROUND", (0, 0), (-1, 0), rl["colors"].HexColor("#E5E7EB")),
                ("TEXTCOLOR", (0, 0), (-1, 0), rl["colors"].HexColor("#111827")),
                ("GRID", (0, 0), (-1, -1), 0.25, rl["colors"].HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl["colors"].white, rl["colors"].HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _traceability_table(rl, styles, evidence, max_items):
    rows = [[
        _paragraph(rl, styles, "Relation Path", "Small"),
        _paragraph(rl, styles, "Evidence Sentence", "Small"),
        _paragraph(rl, styles, "Source Trace", "Small"),
    ]]

    for item in evidence[:max_items]:
        if item.get("direction") == "incoming":
            path = f"{_entity_name(item.get('other_entity', {}))} -[{item.get('relationship', '')}]-> {_entity_name(item.get('target_entity', {}))}"
        else:
            path = f"{_entity_name(item.get('target_entity', {}))} -[{item.get('relationship', '')}]-> {_entity_name(item.get('other_entity', {}))}"

        rows.append(
            [
                _paragraph(rl, styles, _shorten(path, 220), "Small"),
                _paragraph(rl, styles, _shorten(item.get("sentence", ""), 700), "Small"),
                _paragraph(rl, styles, _shorten(_source_line(item), 360), "Small"),
            ]
        )

    table = rl["Table"](rows, colWidths=[53 * rl["mm"], 77 * rl["mm"], 47 * rl["mm"]], repeatRows=1)
    table.setStyle(
        rl["TableStyle"](
            [
                ("BACKGROUND", (0, 0), (-1, 0), rl["colors"].HexColor("#DBEAFE")),
                ("GRID", (0, 0), (-1, -1), 0.25, rl["colors"].HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _append_detailed_evidence(story, rl, styles, evidence, max_items):
    for index, item in enumerate(evidence[:max_items], 1):
        story.append(_paragraph(rl, styles, f"Evidence {index}", "Heading2"))
        story.append(
            _paragraph(
                rl,
                styles,
                f"Direction: {item.get('direction', '')}; relationship: {item.get('relationship', '')}; related entity: {_entity_name(item.get('other_entity', {}))}",
            )
        )
        story.append(_paragraph(rl, styles, f"Evidence sentence: {_shorten(item.get('sentence', ''), 1400)}"))
        story.append(_paragraph(rl, styles, f"Source trace: {_source_line(item)}"))

        best_match = item.get("best_pdf_match") or {}
        excerpt = best_match.get("text_excerpt")
        if excerpt:
            story.append(_paragraph(rl, styles, f"PDF excerpt: {_shorten(excerpt, 1200)}", "Small"))

        llm = item.get("llm_source_verification") or {}
        if llm.get("source_explanation"):
            story.append(_paragraph(rl, styles, f"Source explanation: {_shorten(llm.get('source_explanation'), 1000)}", "Small"))
        if llm.get("relation_interpretation"):
            story.append(_paragraph(rl, styles, f"Relation interpretation: {_shorten(llm.get('relation_interpretation'), 1000)}", "Small"))

        story.append(rl["Spacer"](1, 5 * rl["mm"]))


def build_traceable_pdf_report(result, output_pdf, max_evidence=30):
    rl = _load_reportlab()
    styles = _build_styles(rl)
    output_path = Path(output_pdf)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = rl["SimpleDocTemplate"](
        str(output_path),
        pagesize=rl["A4"],
        rightMargin=16 * rl["mm"],
        leftMargin=16 * rl["mm"],
        topMargin=15 * rl["mm"],
        bottomMargin=15 * rl["mm"],
        title=f"Traceable KG Query Report - {result.get('target', '')}",
    )

    evidence = result.get("evidence") or []
    summary = result.get("summary") or []
    evidence_count = result.get("evidence_count", len(evidence))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    story = [
        _paragraph(rl, styles, "Traceable Knowledge Graph Query Report", "Title"),
        rl["Spacer"](1, 4 * rl["mm"]),
        _paragraph(rl, styles, f"Target entity: {result.get('target', '')}"),
        _paragraph(rl, styles, f"Generated at: {generated_at}"),
        _paragraph(rl, styles, f"Evidence count: {evidence_count}"),
        rl["Spacer"](1, 6 * rl["mm"]),
        _paragraph(rl, styles, "Relationship Summary", "Heading1"),
    ]

    if summary:
        story.append(_summary_table(rl, styles, summary))
    else:
        story.append(_paragraph(rl, styles, "No relationships were found for the target entity."))

    story.extend(
        [
            rl["Spacer"](1, 7 * rl["mm"]),
            _paragraph(rl, styles, "Traceability Map", "Heading1"),
            _paragraph(
                rl,
                styles,
                "Each row links a graph relationship to its evidence sentence and available source provenance. PDF matches with fuzzy scores should be treated as provisional until manually verified.",
                "Small",
            ),
            rl["Spacer"](1, 3 * rl["mm"]),
        ]
    )

    if evidence:
        story.append(_traceability_table(rl, styles, evidence, max_evidence))
        if len(evidence) > max_evidence:
            story.append(
                _paragraph(
                    rl,
                    styles,
                    f"Only the first {max_evidence} evidence items are included in this PDF. The JSON output contains the full query result.",
                    "Caption",
                )
            )
        story.append(rl["PageBreak"]())
        story.append(_paragraph(rl, styles, "Detailed Evidence", "Heading1"))
        _append_detailed_evidence(story, rl, styles, evidence, max_evidence)
    else:
        story.append(_paragraph(rl, styles, "No evidence items are available."))

    doc.build(story)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate a traceable PDF report from a graph query JSON result.")
    parser.add_argument("--input-json", required=True, help="Path to a query result JSON file.")
    parser.add_argument("--output-pdf", required=True, help="Path to write the generated PDF report.")
    parser.add_argument("--max-evidence", type=int, default=30, help="Maximum evidence items included in the PDF.")
    args = parser.parse_args()

    result = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    output_path = build_traceable_pdf_report(result, args.output_pdf, max_evidence=args.max_evidence)
    print(f"Saved traceable PDF report to {output_path}")


if __name__ == "__main__":
    main()
