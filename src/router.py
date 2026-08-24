def route_question(question: str) -> str:
    q = question.lower()
    if any(x in q for x in ["compare", "comparison", "versus", " vs "]):
        return "comparison"
    if any(x in q for x in ["investment thesis", "bull case", "bear case", "catalyst"]):
        return "thesis"
    if any(x in q for x in ["risk", "risks", "regulatory", "competition"]):
        return "risk"
    if any(x in q for x in ["revenue", "margin", "eps", "free cash flow", "debt", "assets"]):
        return "metric"
    return "retrieval"
