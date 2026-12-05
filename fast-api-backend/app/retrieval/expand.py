"""Turn retrieved hits into what the LLM reads (parent sections, full tables, figure data) + citations."""


def build_context(hits: list[dict], max_chars: int = 16000) -> str:
    blocks, total = [], 0
    for h in hits:
        tag = f"[{h['filename']}, p.{h['page']}] ({h['type']}"
        if h.get("section"):
            tag += f", section: {h['section']}"
        if h["type"] == "table":
            tag += f", units: {h.get('units') or '?'} {h.get('currency') or ''}, table_id: {h.get('element_id')}"
        if h["type"] == "figure":
            tag += f", figure_id: {h.get('element_id')}"
        body = h["parent_text"][:6000]
        block = f"{tag})\n{body}"
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n---\n\n".join(blocks)


def citations(hits: list[dict]) -> list[dict]:
    seen, out = set(), []
    for h in hits:
        key = (h["doc_id"], h["page"], h["type"], h.get("element_id"))
        if key in seen:
            continue
        seen.add(key)
        c = {"file": h["filename"], "docId": h["doc_id"], "page": h["page"], "type": h["type"],
             "section": h.get("section", ""), "elementId": h.get("element_id")}
        if h.get("asset"):
            c["assetUrl"] = f"/documents/{h['doc_id']}/assets/{h['asset']}"
        out.append(c)
    return out


# kept for the board modules
format_context = build_context
sources = citations
