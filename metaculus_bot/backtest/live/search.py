"""Identify individual Exa and AskNews results for filtering and evidence attribution."""

import re
from collections.abc import Iterator


def search_result_headers(body: str) -> Iterator[re.Match[str]]:
    # The search formatters write one-line titles; highlights can contain their own Markdown headings.
    return re.finditer(
        r"(?:\A|(?<=\n\n))### .*\n"
        r"(?:(?:Date|Source): .*\n)*(?:URL: (.+)|(?=Published: |Highlights:|Summary: ))",
        body,
    )
