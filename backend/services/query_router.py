import re


class QueryRouter:
    DATASET_OVERVIEW_PATTERNS = [
        r"\bwhat (?:is|are) (?:(?:this|the|my|active|uploaded|current)\s+)+(?:file|dataset|data)\b",
        r"\b(?:describe|summarize|explain) (?:(?:this|the|my|active|uploaded|current)\s+)*(?:file|dataset|data)\b",
        r"\b(?:file|data) (?:summary|overview|profile|schema)\b",
        r"\bwhat is (?:this|the|my) dataset\b",
        r"\bdescribe (?:this|the|my)?\s*dataset\b",
        r"\bdataset (?:summary|overview|profile|schema)\b",
        r"\bwhat (?:columns|fields|headers) (?:are|does)\b",
    ]
    SQL_PATTERNS = [
        r"\bhow many\b",
        r"\bcount\b",
        r"\bsum\b",
        r"\btotal\b",
        r"\baverage\b",
        r"\bavg\b",
        r"\bmean\b",
        r"\bminimum\b",
        r"\bmin\b",
        r"\bmaximum\b",
        r"\bmax\b",
        r"\btop \d+\b",
        r"\bgroup by\b",
        r"\bby\s+[a-zA-Z0-9_ -]+\b",
        r"\bdistinct\b",
        r"\bunique\b",
        r"\btrend\b",
        r"\bover time\b",
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\brows?\b",
        r"\brecords?\b",
        r"\bpatients?\b.*\bmore than\b",
    ]
    KNOWLEDGE_PATTERNS = [
        r"\bexplain\b",
        r"\bsummarize\b",
        r"\bwhy\b",
        r"\bwhat does\b",
        r"\bdescribe\b",
        r"\baccording to\b",
    ]

    def is_dataset_overview(self, question):
        return any(re.search(pattern, question.lower()) for pattern in self.DATASET_OVERVIEW_PATTERNS)

    def route(self, question, schema=None):
        lowered = question.lower()
        if any(re.search(pattern, lowered) for pattern in self.DATASET_OVERVIEW_PATTERNS):
            return "knowledge_base"
        schema = schema or {}
        mentions = lambda name: bool(re.search(r"(?<!\w)" + re.escape(name.lower()).replace("_", "[_ ]") + r"(?!\w)", lowered))
        definition = bool(re.search(r"\b(?:define|definition|meaning|what does|what is|explain)\b", lowered))
        if schema.get("target_candidates") and re.search(r"\b(?:predict|prediction|probability|forecast|risk)\b", lowered):
            return "predictive_agent"
        if any(mentions(name) for name in schema.get("numeric_columns", [])) and not definition:
            return "analytics"
        structured = any(re.search(pattern, lowered) for pattern in self.SQL_PATTERNS)
        knowledge = any(re.search(pattern, lowered) for pattern in self.KNOWLEDGE_PATTERNS)
        high_readmission_risk = bool(re.search(
            r"\b(high|many|frequent).{0,20}readmissions?\b|\breadmissions?.{0,25}(risk|risky|higher risk)\b",
            lowered,
        ))
        if knowledge and (structured or high_readmission_risk):
            return "hybrid"
        if structured and knowledge:
            return "hybrid"
        if structured:
            return "analytics"
        return "knowledge_base"
