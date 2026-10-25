"""Static synonym/abbreviation map for query expansion.

Expands abbreviated or informal query tokens into richer text before
embedding, so that abbreviated queries like 'CGPA' or 'bday' route
correctly through the primary vector search path instead of falling
through to keyword fallback.

The original query string is preserved — expansion text is appended
after it. Lexical overlap and keyword search always receive the user's
original tokens.
"""

SYNONYM_MAP: dict[str, str] = {
    # --- Education (8 entries) ---
    "cgpa": "cumulative grade point average academic performance gpa score",
    "gpa": "grade point average cumulative academic score",
    "uni": "university college institution higher education",
    "hw": "homework assignment coursework task",
    "proj": "project assignment work deliverable",
    "sem": "semester term academic period session",
    "dept": "department faculty division branch",
    "yr": "year academic year grade level",
    # --- Identity / Personal (5 entries) ---
    "birthday": "born birth date",
    "dob": "date of birth birthday born age",
    "bday": "birthday date of birth born celebration",
    "bro": "brother sibling male family",
    "sis": "sister sibling female family",
    "addr": "address location home residence",
    # --- Work / Technology (8 entries) ---
    "dev": "developer development software engineering coding",
    "ml": "machine learning artificial intelligence model training",
    "ai": "artificial intelligence machine learning deep learning",
    "api": "application programming interface service endpoint integration",
    "db": "database storage data persistence",
    "ui": "user interface frontend design layout",
    "ux": "user experience design usability",
    "repo": "repository codebase project source code version control",
    # --- Preferences / Informal (4 entries) ---
    "fav": "favorite preference like enjoy",
    "fave": "favorite preference like enjoy",
    "lang": "language programming spoken written",
    "tech": "technology stack tools programming framework",
}

_PUNCT_STRIP = ".,?!"


def expand_query(query: str) -> str:
    """Expand abbreviated tokens in a query by appending synonym text.

    Splits the query on whitespace and performs a case-insensitive,
    punctuation-stripped exact token lookup against SYNONYM_MAP.
    When one or more tokens match, their expansion strings are appended
    to the ORIGINAL query (preserving original casing and word order).
    Unrecognised tokens pass through unchanged.

    Args:
        query: The user's original query string.

    Returns:
        The original query with expansion text appended if any tokens
        matched, or the original query string unchanged if no matches.
    """
    if not query or not query.strip():
        return query

    additions: list[str] = []
    for token in query.split():
        normalised = token.lower().strip(_PUNCT_STRIP)
        expansion = SYNONYM_MAP.get(normalised)
        if expansion:
            additions.append(expansion)

    if not additions:
        return query

    return query + " " + " ".join(additions)
