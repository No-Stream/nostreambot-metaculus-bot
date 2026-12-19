"""Identify individual Exa and AskNews results for filtering and evidence attribution."""

import re
from collections.abc import Iterator


def search_result_headers(body: str) -> Iterator[re.Match[str]]:
    # Exa titles can span lines and highlights can contain their own Markdown headings.
    return re.finditer(
        r"(?:\A|(?<=\n\n))### .*(?:\n(?!URL: |Published: |Highlights:|Summary: ).+)*\n"
        r"(?:URL: (.+)|(?=Published: |Highlights:|Summary: ))",
        body,
    )
