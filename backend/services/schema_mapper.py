import re

from services.schema_profiler import SchemaProfiler


class SchemaMapper:
    SYNONYMS = {
        "patient": ["patient_nbr", "patient_id", "patient"],
        "patient id": ["patient_nbr", "patient_id"],
        "patient number": ["patient_nbr"],
        "encounter": ["encounter_id"],
        "visit": ["encounter_id"],
        "admission": ["admission_type_id", "admission_source_id"],
        "admission type": ["admission_type_id"],
        "admission source": ["admission_source_id"],
        "discharge": ["discharge_disposition_id"],
        "readmission": ["readmitted"],
        "readmitted": ["readmitted"],
        "readmission status": ["readmitted"],
        "time in hospital": ["time_in_hospital"],
        "hospital stay": ["time_in_hospital"],
        "length of stay": ["time_in_hospital"],
        "age group": ["age"],
        "age range": ["age"],
        "gender": ["gender"],
        "race": ["race"],
        "medical specialty": ["medical_specialty"],
        "specialty": ["medical_specialty"],
        "payer": ["payer_code"],
        "diagnosis": ["diag_1", "diag_2", "diag_3"],
        "primary diagnosis": ["diag_1"],
        "secondary diagnosis": ["diag_2"],
        "tertiary diagnosis": ["diag_3"],
        "medication": ["num_medications"],
        "procedures": ["num_procedures"],
        "lab procedures": ["num_lab_procedures"],
    }

    def map_phrase(self, phrase, profile, minimum_confidence=0.68):
        candidates = self.candidates(phrase, profile)
        if not candidates:
            return None
        best = candidates[0]
        if best["confidence"] < minimum_confidence:
            return None
        if len(candidates) > 1 and best["confidence"] - candidates[1]["confidence"] < 0.08:
            return {
                "ambiguous": True,
                "phrase": phrase,
                "candidates": candidates[:5],
                "confidence": best["confidence"],
            }
        return best

    def candidates(self, phrase, profile):
        normalized_phrase = self.normalize(phrase)
        phrase_tokens = set(self.tokens(phrase))
        results = []
        for column in profile.get("columns", []):
            name = column["name"]
            normalized_column = column.get("normalized") or self.normalize(name)
            column_tokens = set(self.tokens(name))
            score = 0.0
            if normalized_phrase == normalized_column:
                score = 1.0
            elif normalized_phrase and normalized_phrase in normalized_column:
                score = max(score, 0.9)
            elif normalized_column and normalized_column in normalized_phrase:
                score = max(score, 0.86)
            if phrase_tokens and column_tokens:
                overlap = len(phrase_tokens & column_tokens) / len(phrase_tokens | column_tokens)
                score = max(score, min(0.84, overlap + 0.25))
            for synonym, preferred_columns in self.SYNONYMS.items():
                if self.normalize(synonym) in normalized_phrase and name in preferred_columns:
                    score = max(score, 0.94)
            if score > 0:
                results.append({
                    "column": name,
                    "confidence": round(score, 4),
                    "type": column.get("type"),
                    "sample_values": column.get("sample_values", []),
                })
        return sorted(results, key=lambda item: item["confidence"], reverse=True)

    @staticmethod
    def normalize(value):
        return SchemaProfiler.normalize(value)

    @staticmethod
    def tokens(value):
        return re.findall(r"[a-z0-9]+", str(value).lower().replace("_", " "))
