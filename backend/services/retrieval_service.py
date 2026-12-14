import re
from collections import defaultdict


class RetrievalService:
    def __init__(
        self,
        vector_store,
        keyword_search,
        reranker,
        vector_top_k=30,
        keyword_top_k=30,
        rerank_top_k=6,
        relevance_threshold=0.10,
    ):
        self.vector_store = vector_store
        self.keyword_search = keyword_search
        self.reranker = reranker
        self.vector_top_k = vector_top_k
        self.keyword_top_k = keyword_top_k
        self.rerank_top_k = rerank_top_k
        self.relevance_threshold = relevance_threshold

    def retrieve(self, query, active_file=None, metadata_filter=None, uploaded_files=None):
        query_str = str(query or "")
        query_lower = query_str.lower()

        # Build set of valid session files (allowed sources for this request)
        valid_session_files = set()
        if uploaded_files:
            valid_session_files = {str(f).lower() for f in uploaded_files if f}
        if not valid_session_files and active_file:
            valid_session_files.add(str(active_file).lower())

        # Detect if this is a single active-file query
        single_file_patterns = [
            r"\bthe file\b", r"\bthis file\b", r"\bthe document\b", r"\bthis document\b",
            r"\bthe dataset\b", r"\bthis dataset\b", r"\bwhat is in this\b", r"\babout the file\b"
        ]
        is_single_file_query = False
        if active_file:
            if len(valid_session_files) <= 1:
                is_single_file_query = True
            elif any(re.search(p, query_lower) for p in single_file_patterns):
                # Verify query does not explicitly name another session file
                other_files = [f for f in valid_session_files if f != str(active_file).lower()]
                if not any(f.rsplit(".", 1)[0] in query_lower for f in other_files):
                    is_single_file_query = True

        # 1. Discover all indexed source files (strictly filtered to active session files)
        all_sources = set()
        if hasattr(self.keyword_search, "_documents"):
            for doc in self.keyword_search._documents.values():
                meta = doc.get("metadata") or {}
                fn = meta.get("filename") or meta.get("source_filename")
                stage = meta.get("stage")
                if fn and not fn.endswith("_export.csv") and stage != "storage_exports":
                    fn_str = str(fn)
                    if not valid_session_files or fn_str.lower() in valid_session_files:
                        all_sources.add(fn_str)

        # 2. Identify active and matched source files from query
        if is_single_file_query and active_file:
            matched_sources = {active_file}
        else:
            matched_sources = self._identify_target_sources(query_str, active_file, all_sources)

        # 3. Retrieve candidates globally and per-source with session boundary enforcement
        candidates = {}

        def _is_allowed(meta):
            if not meta:
                return False
            cf = str(meta.get("filename") or meta.get("source_filename") or "").lower()
            if is_single_file_query and active_file:
                return cf == str(active_file).lower() or meta.get("dataset_filename") == active_file
            if valid_session_files:
                return cf in valid_session_files or meta.get("dataset_filename") in valid_session_files
            return True

        # Global vector search
        global_vec = self.vector_store.similarity_search(
            query_str,
            limit=self.vector_top_k * 2,
            metadata_filter=metadata_filter,
        )
        for r in global_vec:
            meta = r.get("metadata") or {}
            if not _is_allowed(meta):
                continue
            candidates[r["id"]] = {
                "id": r["id"],
                "text": str(r.get("text") or ""),
                "metadata": meta,
                "vector_score": float(r.get("vector_score", 0.0)),
                "keyword_score": 0.0,
                "fused_score": 0.0,
            }

        # Global keyword search
        global_kw = self.keyword_search.search(
            query_str,
            limit=self.keyword_top_k * 2,
            metadata_filter=metadata_filter,
        )
        for r in global_kw:
            meta = r.get("metadata") or {}
            if not _is_allowed(meta):
                continue
            if r["id"] in candidates:
                candidates[r["id"]]["keyword_score"] = float(r.get("keyword_score", 0.0))
            else:
                candidates[r["id"]] = {
                    "id": r["id"],
                    "text": str(r.get("text") or ""),
                    "metadata": meta,
                    "vector_score": 0.0,
                    "keyword_score": float(r.get("keyword_score", 0.0)),
                    "fused_score": 0.0,
                }

        # Targeted per-source retrieval for every matched or active file
        for src in matched_sources:
            src_kw = self.keyword_search.search(query_str, limit=15, metadata_filter={"filename": src})
            for r in src_kw:
                meta = r.get("metadata") or {}
                if not _is_allowed(meta):
                    continue
                if r["id"] in candidates:
                    candidates[r["id"]]["keyword_score"] = max(candidates[r["id"]]["keyword_score"], float(r.get("keyword_score", 0.0)))
                else:
                    candidates[r["id"]] = {
                        "id": r["id"],
                        "text": str(r.get("text") or ""),
                        "metadata": meta,
                        "vector_score": 0.0,
                        "keyword_score": float(r.get("keyword_score", 0.0)),
                        "fused_score": 0.0,
                    }

            src_vec = self.vector_store.similarity_search(query_str, limit=15, metadata_filter={"filename": src})
            for r in src_vec:
                meta = r.get("metadata") or {}
                if not _is_allowed(meta):
                    continue
                if r["id"] in candidates:
                    candidates[r["id"]]["vector_score"] = max(candidates[r["id"]]["vector_score"], float(r.get("vector_score", 0.0)))
                else:
                    candidates[r["id"]] = {
                        "id": r["id"],
                        "text": str(r.get("text") or ""),
                        "metadata": meta,
                        "vector_score": float(r.get("vector_score", 0.0)),
                        "keyword_score": 0.0,
                        "fused_score": 0.0,
                    }

        # 4. Cross-document Entity Linking: extract Patient/Encounter/Subject IDs prioritizing clinical notes/active file
        if not is_single_file_query:
            primary_entity_ids = []
            secondary_entity_ids = []
            for c in candidates.values():
                fn = str(c.get("metadata", {}).get("filename", "")).lower()
                text = str(c.get("text", ""))
                matches = re.findall(r'["\']?(?:patient[_\s]*(?:number|nbr|num|id)|encounter[_\s]*id|mrn)["\']?[\s:=]+["\']?(\d{4,12})["\']?', text, re.I)
                if matches:
                    if any(m in fn for m in ["json", "note", "doc"]) or (active_file and str(active_file).lower() in fn):
                        primary_entity_ids.extend(matches)
                    else:
                        secondary_entity_ids.extend(matches)

            unique_entity_ids = list(dict.fromkeys(primary_entity_ids + secondary_entity_ids))
            if unique_entity_ids:
                for entity_id in unique_entity_ids[:6]:
                    entity_results = self.keyword_search.search(entity_id, limit=6)
                    for r in entity_results:
                        meta = r.get("metadata") or {}
                        if not _is_allowed(meta):
                            continue
                        if r["id"] not in candidates:
                            candidates[r["id"]] = {
                                "id": r["id"],
                                "text": str(r.get("text") or ""),
                                "metadata": meta,
                                "vector_score": 0.80,
                                "keyword_score": float(r.get("keyword_score", 0.0)),
                                "fused_score": 0.0,
                                "entity_linked": True,
                            }
                        else:
                            candidates[r["id"]]["entity_linked"] = True

        # 5. Score boosting and fusion
        fused = list(candidates.values())
        for item in fused:
            metadata = item.get("metadata", {})
            chunk_file = str(metadata.get("filename") or metadata.get("source_filename") or "").lower()

            base_fused = (item["vector_score"] * 0.6) + (min(item["keyword_score"] / 20.0, 1.0) * 0.4)
            item["fused_score"] = base_fused

            if active_file and (chunk_file == str(active_file).lower() or metadata.get("dataset_filename") == active_file):
                item["fused_score"] += 0.20
            if any(chunk_file == str(src).lower() for src in matched_sources):
                item["fused_score"] += 0.25
            if item.get("entity_linked"):
                item["fused_score"] += 0.35
            if metadata.get("stage") == "metadata_layer":
                item["fused_score"] += 0.20
            if metadata.get("section_type") == "schema":
                item["fused_score"] += 0.20

        fused.sort(key=lambda item: item["fused_score"], reverse=True)
        eligible = [
            item for item in fused
            if item.get("vector_score", 0.0) >= self.relevance_threshold
            or item.get("keyword_score", 0.0) > 0
            or item.get("entity_linked")
            or item.get("metadata", {}).get("section_type") == "schema"
        ]

        # 6. Build balanced candidate pool for reranker to ensure representation from every matched source
        by_source_candidates = defaultdict(list)
        for item in eligible:
            fn = str(item.get("metadata", {}).get("filename") or item.get("metadata", {}).get("source_filename") or "default").lower()
            by_source_candidates[fn].append(item)

        candidates_for_rerank = []
        # First ensure all matched source candidates are present
        for src in matched_sources:
            src_lower = str(src).lower()
            matching_keys = [k for k in by_source_candidates if k == src_lower or k.startswith(src_lower.rsplit(".", 1)[0])]
            for mk in matching_keys:
                for item in by_source_candidates[mk]:
                    if item not in candidates_for_rerank:
                        candidates_for_rerank.append(item)

        # Ensure all entity linked items are present
        for item in eligible:
            if item.get("entity_linked") and item not in candidates_for_rerank:
                candidates_for_rerank.append(item)

        # Add remaining high scoring eligible items up to cap
        for item in eligible:
            if len(candidates_for_rerank) >= 80:
                break
            if item not in candidates_for_rerank:
                candidates_for_rerank.append(item)

        # Rerank all candidate items without truncating so every source retains its scores
        reranked = self.reranker.rerank(query_str, candidates_for_rerank, limit=len(candidates_for_rerank))

        # 7. Source Diversity & Balance in final selection
        final_results = self._select_diverse_sources(reranked, matched_sources, target_k=self.rerank_top_k)
        return final_results

    def _identify_target_sources(self, query, active_file, all_sources):
        matched = set()
        clean_sources = [s for s in all_sources if not str(s).endswith("_export.csv")]
        if active_file and not str(active_file).endswith("_export.csv"):
            matched.add(active_file)

        q_lower = query.lower()
        q_clean = re.sub(r"[^a-z0-9]", "", q_lower)

        for src in clean_sources:
            src_lower = src.lower()
            src_base = src_lower.rsplit(".", 1)[0]
            src_clean = re.sub(r"[^a-z0-9]", "", src_base)

            # Direct substring or cleaned substring match
            if src_clean in q_clean or src_base in q_lower:
                matched.add(src)
                continue

            # Tokenized match (e.g. "doctor", "notes" matches "doctor-note.json")
            tokens = [t for t in re.split(r"[^a-z0-9]+", src_base) if len(t) >= 3]
            if tokens and all(t in q_lower or t.rstrip("s") in q_lower or t + "s" in q_lower for t in tokens):
                matched.add(src)

        return matched

    def _canonical_source_name(self, filename):
        name = str(filename or "").lower()
        base = name.rsplit(".", 1)[0]
        base = re.sub(r"_(?:postgresql|mongodb|duckdb|sqlite|mysql)_export", "", base)
        base = re.sub(r"[_\s-]+", "_", base).strip("_")
        return base

    def _select_diverse_sources(self, reranked_items, matched_sources, target_k=6):
        if not reranked_items:
            return []

        by_canonical = defaultdict(list)
        for item in reranked_items:
            fn = item.get("metadata", {}).get("filename") or item.get("metadata", {}).get("source_filename") or "default"
            canon = self._canonical_source_name(fn)
            by_canonical[canon].append(item)

        canonical_matched = list(dict.fromkeys(self._canonical_source_name(src) for src in matched_sources if src))

        selected = []
        seen_texts = set()
        max_per_canon = max(2, target_k // max(len(canonical_matched), 1))

        # 1. Guarantee top items from each matched canonical source
        for canon in canonical_matched:
            if canon in by_canonical:
                items = sorted(by_canonical[canon], key=lambda x: (x.get("entity_linked", False), x.get("rerank_score", 0.0)), reverse=True)
                added = 0
                for item in items:
                    if added >= max_per_canon:
                        break
                    # Normalize text snippet to avoid duplicate row exports across raw vs DB
                    text_val = str(item.get("text") or "")
                    text_sig = re.sub(r"\s+", " ", text_val[:100]).strip()
                    if text_sig in seen_texts:
                        continue
                    seen_texts.add(text_sig)
                    selected.append(item)
                    added += 1

        # 2. Add any remaining entity-linked items
        for item in reranked_items:
            if len(selected) >= target_k:
                break
            if item.get("entity_linked"):
                text_val = str(item.get("text") or "")
                text_sig = re.sub(r"\s+", " ", text_val[:100]).strip()
                if text_sig not in seen_texts:
                    seen_texts.add(text_sig)
                    selected.append(item)

        # 3. Fill remaining slots with highest scoring items
        for item in reranked_items:
            if len(selected) >= target_k:
                break
            text_val = str(item.get("text") or "")
            text_sig = re.sub(r"\s+", " ", text_val[:100]).strip()
            if text_sig not in seen_texts:
                seen_texts.add(text_sig)
                selected.append(item)

        return selected[:target_k]
