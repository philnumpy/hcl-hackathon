"""Turn legislation.gov.uk Markdown into plain text a reader can check at a glance.

Only presentation changes here: citations keep the verbatim source text, so every quote can still
be verified against its chunk."""

import re

# [F1](#commentary-key-... "View the commentary text for this item"): editorial footnote links.
_FOOTNOTE_LINK = re.compile(r'\[[A-Z]?\d+\]\(#[^)\s]*(?:\s+"[^"]*")?\)')
# [Sch. 15 para. 11(2C)](/id/ukpga/2003/14/schedule/15 "Go to Sch. 15"): keep the link text.
_LINK = re.compile(r'\[([^\]]*)\]\((?:/|https?://|#)[^)\s]*(?:\s+"[^"]*")?\)')
# Amendment brackets, sometimes opened with the amendment's footnote number: "[F2 text]".
_AMENDMENT_OPEN = re.compile(r"\[(?:[FICMX]\d+\s*)?")
# Territorial extent markers glued to headings and text: "Trustees U.K.", "option.U.K.", "E+W+S".
_MARKER = r"(?:U\.K\.|E\+W\+S\+N\.I\.|E\+W\+S|E\+W|S\+N\.I\.|N\.I\.)"
# Glued to the previous word, or glued to the next heading; "the U.K. economy" stays.
_EXTENT = re.compile(rf"(?<=\S){_MARKER}(?=\s|$|[A-Z“\"(])|\s{_MARKER}(?=$|[A-Z“\"(])", re.M)
_OMITTED = re.compile(r"(?:\.\s*){4,}")
# A provision number glued to its text: "74(1)The", "(3)“Charity”", "(a)in relation", "194Charities".
_GLUED_PROVISION = re.compile(r"(\([A-Za-z0-9]{1,5}\))(?=[A-Za-z“\"‘'])")
_GLUED_NUMBER = re.compile(r"^(\d+[A-Z]*)(?=[A-Z][a-z])")


def readable(text: str) -> str:
    """One line of plain text: no links, footnote markers, Markdown marks or extent markers."""
    text = _FOOTNOTE_LINK.sub("", text or "")
    text = _LINK.sub(r"\1", text)
    text = _AMENDMENT_OPEN.sub("", text).replace("]", "")
    text = text.replace("**", " ").replace("__", " ")
    text = re.sub(r"(?m)^\s*#+\s*", "", text)
    text = _EXTENT.sub(" ", text)
    text = _OMITTED.sub(" … (text omitted) ", text)
    text = _GLUED_NUMBER.sub(r"\1 ", " ".join(text.split()))
    text = _GLUED_PROVISION.sub(r"\1 ", text)
    return " ".join(text.split()).strip(" *")


def readable_section(label: str | None) -> str:
    """A section path such as '**Part 9**U.K.Trustees / Duty to make paymentsU.K.' as
    'Part 9 › Trustees › Duty to make payments'."""
    if not label:
        return ""
    steps = [readable(step) for step in label.split(" / ")]
    return " › ".join(step for step in steps if step)


def markdown_safe(text: str) -> str:
    """Escape the characters Streamlit's Markdown would treat as formatting or maths."""
    return re.sub(r"([\\`*_$<>|])", r"\\\1", text)
