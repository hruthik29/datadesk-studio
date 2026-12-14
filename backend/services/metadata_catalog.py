"""Versioned semantic definitions and data-validated relationships for local sources."""
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
from collections import Counter

from services.dataset_metadata import DatasetMetadata


class MetadataConflict(ValueError):
    pass


class MetadataCatalog:
    _lock = threading.RLock()

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir or Path(__file__).resolve().parent.parent / 'data')
        self.registry = self.data_dir / 'pipeline/metadata/source_definitions.json'
        self.extracted = DatasetMetadata(data_dir=self.data_dir)

    def resolve(self, name):
        if not isinstance(name, str) or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Source must be an uploaded filename, not a path.')
        for folder in ('pipeline/cleaned', 'pipeline/raw', 'pipeline/storage_exports', 'pipeline/streaming', 'uploads', 'documents', ''):
            candidate = self.data_dir / folder / name
            if candidate.is_file() and candidate.resolve().is_relative_to(self.data_dir.resolve()):
                return candidate
        raise ValueError(f'Source `{name}` is not available in this workspace.')

    @staticmethod
    def checksum(path):
        hasher = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''): hasher.update(block)
        return hasher.hexdigest()

    def records(self, name):
        path = self.resolve(name)
        if path.suffix.lower() == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as handle:
                return list(csv.DictReader(handle))
        if path.suffix.lower() == '.xlsx':
            from openpyxl import load_workbook
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                rows = workbook.worksheets[0].iter_rows(values_only=True)
                headers = [str(value) for value in next(rows, ())]
                return [dict(zip(headers, row)) for row in rows]
            finally: workbook.close()
        if path.suffix.lower() == '.json':
            value = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(value, dict): value = value.get('records', [value])
            if isinstance(value, list) and all(isinstance(row, dict) for row in value): return value
        return []

    def physical(self, name):
        path = self.resolve(name)
        if path.suffix.lower() in {'.csv', '.xlsx'}:
            profile = self.extracted.schema(name)
        else:
            records = self.records(name) if path.suffix.lower() == '.json' else []
            columns = sorted({key for row in records for key in row})
            profile = {'source': name, 'columns': columns, 'column_types': {key: 'text' for key in columns},
                       'id_columns': [key for key in columns if DatasetMetadata.is_identifier(key)],
                       'numeric_columns': [], 'target_candidates': []}
        return {**profile, 'source': name, 'path': str(path), 'checksum': self.checksum(path),
                'is_table': path.suffix.lower() in {'.csv', '.xlsx'}}

    def _read(self):
        if not self.registry.exists(): return {}
        value = json.loads(self.registry.read_text(encoding='utf-8'))
        return value.get('sources', {})

    def get(self, name):
        physical = self.physical(name)
        with self._lock: entry = self._read().get(name, {})
        stale = bool(entry and entry['source_checksum'] != physical['checksum'])
        for relation in entry.get('metadata',{}).get('relationships',[]):
            try:
                relation['stale'] = stale or relation.get('verification',{}).get('target_checksum') != self.physical(relation['target_file'])['checksum']
            except (ValueError,KeyError): relation['stale'] = True
        return {'filename': name, 'revision': entry.get('revision', 0), 'source_checksum': physical['checksum'],
                'stored_checksum': entry.get('source_checksum'), 'stale': stale, 'schema': physical,
                'metadata': entry.get('metadata', {}), 'text_layers': self.extracted.documents(name)}

    def put(self, name, revision, checksum, metadata):
        if not isinstance(revision,int) or isinstance(revision,bool) or revision<0:
            raise ValueError('Metadata revision must be a nonnegative integer.')
        physical = self.physical(name)
        if checksum != physical['checksum']: raise MetadataConflict('The source file changed. Reload and reconfirm its metadata.')
        if not isinstance(metadata, dict): raise ValueError('Metadata must be an object.')
        if any(not isinstance(metadata.get(key,''),str) for key in ('description','grain')):
            raise ValueError('Description and row grain must be text.')
        allowed = {'description', 'grain', 'columns', 'relationships', 'temporal_rule', 'entity_key', 'time_key'}
        if set(metadata) - allowed: raise ValueError('Unknown metadata properties; physical types cannot be overridden.')
        columns = metadata.get('columns', {})
        if not isinstance(columns, dict) or set(columns) - set(physical['columns']): raise ValueError('Metadata references an unknown physical column.')
        for field, definition in columns.items():
            if not isinstance(definition, dict) or set(definition) - {'description','aliases','unit','missing_values','role','outcome_codes'}:
                raise ValueError(f'Invalid definition for {field}; physical types are authoritative.')
            if not isinstance(definition.get('aliases', []), list) or not all(isinstance(item, str) for item in definition.get('aliases', [])):
                raise ValueError('Aliases must be a list of text values.')
            if definition.get('role') not in (None, 'identifier', 'feature', 'target', 'timestamp'):
                raise ValueError('Invalid column role.')
            if not isinstance(definition.get('outcome_codes', {}), dict): raise ValueError('Outcome codes must be a mapping.')
            if not all(isinstance(value,str) for value in definition.get('outcome_codes',{}).values()): raise ValueError('Outcome meanings must be text.')
            if not isinstance(definition.get('missing_values', []), list): raise ValueError('Missing markers must be a list.')
            if not isinstance(definition.get('unit', ''), str): raise ValueError('Units must be text.')
        for key in ('entity_key', 'time_key'):
            if metadata.get(key) and metadata[key] not in physical['columns']: raise ValueError(f'Unknown {key}.')
        if metadata.get('temporal_rule') not in (None, '', 'latest'):
            raise ValueError('Only a confirmed latest-record temporal rule is supported.')
        relationships = metadata.get('relationships', [])
        if not isinstance(relationships, list): raise ValueError('Relationships must be a list.')
        verified = []
        for relation in relationships:
            if not isinstance(relation, dict): raise ValueError('Invalid relationship.')
            relation = dict(relation)
            if not isinstance(relation.get('confirmed',False),bool): raise ValueError('Relationship confirmation must be a boolean.')
            relation.pop('stale',None)
            if relation.get('confirmed'):
                relation['verification'] = self.validate_relationship(name, relation, metadata)
            else: relation.pop('verification', None)
            verified.append(relation)
        updated = {**metadata, 'relationships': verified}
        if len(json.dumps(updated)) > 100000: raise ValueError('Metadata is too large.')
        with self._lock:
            sources = self._read()
            if revision != sources.get(name, {}).get('revision', 0): raise MetadataConflict('Metadata was edited elsewhere. Reload before saving.')
            sources[name] = {'revision': revision + 1, 'source_checksum': checksum, 'metadata': updated}
            self.registry.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.registry.with_suffix('.tmp')
            temporary.write_text(json.dumps({'version': 1, 'sources': sources}, indent=2), encoding='utf-8')
            os.replace(temporary, self.registry)
        return self.get(name)

    def validate_relationship(self, source, relation, pending_metadata=None):
        if not relation.get('confirmed'): raise ValueError('Relationship requires user confirmation.')
        target = relation.get('target_file')
        if target == source: raise ValueError('Self joins are not supported.')
        left, right = self.physical(source), self.physical(target)
        source_key, target_key = relation.get('source_key'), relation.get('target_key')
        if source_key not in left['columns'] or target_key not in right['columns']: raise ValueError('Relationship keys must exist in both physical schemas.')
        cardinality = relation.get('cardinality')
        if cardinality not in {'one_to_one', 'many_to_one', 'one_to_many'}: raise ValueError('Many-to-many or unspecified cardinality is not supported.')
        left_values = [row.get(source_key) for row in self.records(source)]
        right_values = [row.get(target_key) for row in self.records(target)]
        with self._lock: saved = self._read()
        left_metadata = pending_metadata if pending_metadata is not None else saved.get(source,{}).get('metadata',{})
        right_metadata = saved.get(target,{}).get('metadata',{})
        left_markers = left_metadata.get('columns',{}).get(source_key,{}).get('missing_values',[])
        right_markers = right_metadata.get('columns',{}).get(target_key,{}).get('missing_values',[])
        missing = lambda value, markers: value is None or value == '' or value in markers
        l = [value for value in left_values if not missing(value,left_markers)]
        r = [value for value in right_values if not missing(value,right_markers)]
        if any(not isinstance(value, (str, int, float)) for value in l+r): raise ValueError('Join keys must be scalar values.')
        if l and r and {type(value).__name__ for value in l} != {type(value).__name__ for value in r}:
            raise ValueError('Key representations differ; no implicit normalization or conversion is allowed.')
        if cardinality in {'one_to_one', 'one_to_many'} and len(set(l)) != len(l): raise ValueError('The source key is not unique as declared.')
        if cardinality in {'one_to_one', 'many_to_one'} and len(set(r)) != len(r): raise ValueError('The target key is not unique as declared.')
        left_set, right_set = set(l), set(r)
        return {'source_checksum': left['checksum'], 'target_checksum': right['checksum'],
                'counting_scope': 'full_sources_before_question_filters',
                'source_missing_keys': len(left_values)-len(l), 'target_missing_keys': len(right_values)-len(r),
                'source_unmatched_rows': sum(value not in right_set for value in l),
                'target_unmatched_rows': sum(value not in left_set for value in r)}

    def relationship(self, source, target):
        entry = self.get(source)
        if entry['stale']: raise ValueError(f'Metadata for {source} is stale; reconfirm the relationship.')
        choices={(rel.get('source_key'),rel.get('target_key'),rel.get('cardinality')) for rel in entry['metadata'].get('relationships',[]) if rel.get('target_file')==target and rel.get('confirmed')}
        if len(choices)>1: raise ValueError('Multiple confirmed relationships could change this join. Specify and retain the intended key relationship.')
        for relation in entry['metadata'].get('relationships', []):
            if relation.get('target_file') == target and relation.get('confirmed'):
                current = self.validate_relationship(source, relation)
                old = relation.get('verification', {})
                if any(old.get(key) != current[key] for key in ('source_checksum','target_checksum')):
                    raise ValueError('A linked file changed. Reconfirm the relationship before joining.')
                return {**relation, 'source_file': source, 'verification': current}
        return None
