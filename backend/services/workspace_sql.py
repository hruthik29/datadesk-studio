"""Execute only selected tables and confirmed equality joins in an isolated DuckDB."""
import json
import re
from pathlib import Path


def quote(value): return '"' + str(value).replace('"', '""') + '"'


def validate(sql, schemas, relationships=(), required=()):
    import sqlglot
    from sqlglot import exp
    if not isinstance(sql, str) or not sql.strip(): raise ValueError('A read-only SELECT is required.')
    if any(value in sql for value in (';', '--', '/*', '*/')): raise ValueError('SQL must be one statement without comments.')
    tree = sqlglot.parse_one(sql, read='duckdb')
    if not isinstance(tree, exp.Select) or any(tree.args.get(key) for key in ('with', 'with_', 'into')):
        raise ValueError('Only a direct SELECT over selected tables is supported.')
    if any(isinstance(node, (exp.Subquery, exp.Union)) for node in tree.walk()): raise ValueError('Nested or union queries require a separate supported plan.')
    aliases = {}
    used = set()
    for table in tree.find_all(exp.Table):
        if table.name not in schemas or table.db or table.catalog: raise ValueError('Query references an unselected table.')
        if table.name in used: raise ValueError('Self joins are not supported.')
        aliases[table.alias_or_name] = table.name
        used.add(table.name)
    if not used or not set(required).issubset(used): raise ValueError('The query must use every explicitly requested table.')
    output_aliases = {item.alias for item in tree.expressions if item.alias}
    def resolve(column):
        if column.name == '*': return None
        if column.table:
            table = aliases.get(column.table)
            if not table or column.name not in schemas[table]: raise ValueError(f'Unknown qualified column {column.sql()}.')
            return table, column.name
        owners = [table for table in used if column.name in schemas[table]]
        if not owners and column.name in output_aliases: return None
        if len(owners) != 1: raise ValueError(f'Unknown or ambiguous column `{column.name}`; qualify it with its table alias.')
        return owners[0], column.name
    for column in tree.find_all(exp.Column): resolve(column)
    for predicate in tree.walk():
        if not isinstance(predicate,(exp.EQ,exp.GT,exp.GTE,exp.LT,exp.LTE,exp.NEQ)): continue
        if isinstance(predicate.left,exp.Column) and isinstance(predicate.right,exp.Column):
            left,right=resolve(predicate.left),resolve(predicate.right)
            if left and right and left[0]!=right[0] and (not isinstance(predicate,exp.EQ) or not any(
                {left,right}=={(rel['source_alias'],rel['source_key']),(rel['target_alias'],rel['target_key'])} for rel in relationships)):
                raise ValueError('Cross-source comparisons must use confirmed equality keys; an unverified join cannot be moved into WHERE.')
    for function in tree.find_all(exp.Anonymous):
        if function.name.lower() not in {'round','coalesce','nullif','abs','lower','upper','trim'}:
            raise ValueError('Unsupported SQL function.')
    for join in tree.find_all(exp.Join):
        if str(join.args.get('kind', '')).upper() == 'CROSS' or not join.args.get('on'):
            raise ValueError('Cross joins and joins without confirmed keys are forbidden.')
        on = join.args['on']
        conditions = list(on.flatten()) if isinstance(on, exp.And) else [on]
        for condition in conditions:
            if not isinstance(condition, exp.EQ) or not isinstance(condition.left, exp.Column) or not isinstance(condition.right, exp.Column):
                raise ValueError('Only confirmed equality join keys are permitted.')
            pair = {resolve(condition.left), resolve(condition.right)}
            if not any(pair == {(rel['source_alias'], rel['source_key']), (rel['target_alias'], rel['target_key'])} for rel in relationships):
                raise ValueError('The SQL join uses an unconfirmed relationship.')
    if len(used) > 1 and len(list(tree.find_all(exp.Join))) != len(used)-1:
        raise ValueError('Every table must be connected through verified joins.')
    if not tree.args.get('limit') and (tree.args.get('group') or not any(isinstance(node, exp.AggFunc) for node in tree.walk())):
        sql = sql + ' LIMIT 200'
    elif tree.args.get('limit'):
        try:
            if int(tree.args['limit'].expression.name) > 200 and tree.args.get('group'): raise ValueError('Grouped result limit exceeds 200.')
        except (TypeError, AttributeError): raise ValueError('Unsupported row limit.')
    return sql


def execute_plan(catalog, entries, relationships, plan):
    import duckdb
    import pandas as pd
    aliases = {f't{index+1}': entry for index, entry in enumerate(entries)}
    schemas = {alias: set(entry['schema']['columns']) for alias, entry in aliases.items()}
    column_units = {alias:{name:definition.get('unit') for name,definition in entry.get('metadata',{}).get('columns',{}).items()} for alias,entry in aliases.items()}
    relations = [{**rel, 'source_alias':next(a for a,e in aliases.items() if e['filename']==rel['source_file']),
                  'target_alias':next(a for a,e in aliases.items() if e['filename']==rel['target_file'])} for rel in relationships]
    connection = duckdb.connect(':memory:')
    missing = []
    try:
        connection.execute('SET threads TO 2')
        for alias, entry in aliases.items():
            keys = {rel['source_key'] for rel in relationships if rel['source_file']==entry['filename']} | {
                rel['target_key'] for rel in relationships if rel['target_file']==entry['filename']}
            keys |= set(entry['schema'].get('id_columns',[])) | {
                name for name,definition in entry.get('metadata',{}).get('columns',{}).items() if definition.get('role')=='identifier'}
            path = Path(entry['schema']['path'])
            if path.suffix.lower()=='.csv':
                relation = connection.read_csv(str(path), header=True, dtype={key:'VARCHAR' for key in keys} or None)
                relation.create_view(alias+'_raw')
            else:
                frame = pd.DataFrame(catalog.records(entry['filename']))
                for key in keys: frame[key] = frame[key].map(lambda value: str(value) if value is not None else None)
                connection.register(alias+'_raw', frame)
            projections = []
            for name in schemas[alias]:
                definition = entry.get('metadata', {}).get('columns', {}).get(name, {})
                markers = definition.get('missing_values', [])
                expression = quote(name)
                if markers:
                    literals = ','.join("'"+str(value).replace("'","''")+"'" for value in markers)
                    expression = f'CASE WHEN CAST({quote(name)} AS VARCHAR) IN ({literals}) THEN NULL ELSE {quote(name)} END'
                    if entry['schema'].get('column_types',{}).get(name)=='number' and name not in keys:
                        expression = f'CAST(({expression}) AS DOUBLE)'
                    missing.append({'file':entry['filename'],'column':name,'markers':markers})
                projections.append(f'{expression} AS {quote(name)}')
            connection.execute(f'CREATE VIEW {alias} AS SELECT '+','.join(projections)+f' FROM {alias}_raw')
        aggregation_plan = plan.get('aggregations', {})
        for rel in relations:
            if plan.get('mode')=='compare': continue
            if rel['cardinality'] == 'one_to_many':
                alias, key = rel['target_alias'], rel['target_key']
            elif rel['cardinality'] == 'many_to_one' and plan.get('grain') == aliases[rel['target_alias']].get('metadata',{}).get('grain'):
                alias, key = rel['source_alias'], rel['source_key']
            else: continue
            spec = aggregation_plan.get(alias)
            if not spec or spec.get('group_by') != key:
                raise ValueError('Aggregate the child table by its verified parent key before a one-to-many join.')
        for alias, spec in aggregation_plan.items():
            if alias not in schemas: raise ValueError('Aggregation references an unselected table.')
            key = spec.get('group_by')
            if key not in schemas[alias]: raise ValueError('Unknown aggregation key.')
            expressions = [quote(key)]
            new_columns = {key}
            aggregated_units={key:column_units[alias].get(key)}
            for metric in spec.get('metrics', []):
                function, column, name = str(metric.get('function','')).upper(), metric.get('column'), metric.get('alias')
                if function not in {'COUNT','SUM','AVG','MIN','MAX'} or (column!='*' and column not in schemas[alias]) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',str(name)):
                    raise ValueError('Invalid child aggregation metric.')
                if column == '*' and function != 'COUNT': raise ValueError('Only COUNT supports *.')
                expressions.append(f'{function}({"*" if column=="*" else quote(column)}) AS {quote(name)}')
                new_columns.add(name)
                aggregated_units[name]='records' if function=='COUNT' else column_units[alias].get(column)
            if len(expressions)==1: raise ValueError('A child aggregation requires an explicit metric.')
            filter_sql = spec.get('filter_sql') or ''
            if filter_sql:
                validate(f'SELECT * FROM {alias} WHERE {filter_sql}', {alias:schemas[alias]})
            connection.execute(f'CREATE TEMP TABLE {alias}_aggregated AS SELECT '+','.join(expressions)+f' FROM {alias} '+(f'WHERE {filter_sql} ' if filter_sql else '')+f'GROUP BY {quote(key)}')
            connection.execute(f'DROP VIEW {alias}')
            connection.execute(f'CREATE VIEW {alias} AS SELECT * FROM {alias}_aggregated')
            schemas[alias] = new_columns
            column_units[alias]=aggregated_units
        def run(sql, allowed, required):
            import sqlglot
            from sqlglot import exp
            if not isinstance(sql,str): raise ValueError('A read-only SELECT is required.')
            sql=sql.strip().removesuffix(';').strip()
            if any(token in sql for token in (';','--','/*','*/')):
                raise ValueError('SQL must be one statement without comments.')
            tree = sqlglot.parse_one(sql,read='duckdb')
            # Translate an exact selected source name to its server alias. This
            # does not add a table to the allowed namespace.
            selected_names = {name:alias for alias,entry in aliases.items() for name in (entry['filename'],Path(entry['filename']).stem)}
            renamed = {}
            for table in tree.find_all(exp.Table):
                if table.name in aliases and not table.db and not table.catalog: continue
                selected_name = f'{table.db}.{table.name}' if table.db else table.name
                if selected_name in selected_names and not table.catalog:
                    previous = selected_name;target = selected_names[previous]
                    if not table.alias:
                        renamed[previous]=target
                        renamed[Path(previous).stem]=target
                    table.set('this',exp.to_identifier(target))
                    table.set('db',None)
            for column in tree.find_all(exp.Column):
                if column.table in renamed: column.set('table',exp.to_identifier(renamed[column.table]))
            sql = tree.sql(dialect='duckdb')
            validated = validate(sql, allowed, relations, required)
            if plan.get('required_grouping'):
                group=tree.args.get('group')
                actual={column.name.lower() for column in group.find_all(exp.Column)} if group else set()
                if actual!=set(plan['required_grouping']):
                    raise ValueError('The final grouping does not match the requested category; no incorrectly grouped result was returned.')
            def averages_requested_column(average):
                value=average.this
                while isinstance(value,(exp.Cast,exp.TryCast)): value=value.this
                return isinstance(value,exp.Column) and value.name==plan.get('required_average_column')
            if plan.get('required_average_column') and not any(averages_requested_column(average) for average in tree.find_all(exp.Avg)):
                raise ValueError('The requested average metric is missing; no substitute outcome calculation was returned.')
            table_names = {table.alias_or_name: table.name for table in tree.find_all(exp.Table)}
            for operation in tree.walk():
                if not isinstance(operation,(exp.Add,exp.Sub)): continue
                units=set()
                for column in operation.find_all(exp.Column):
                    owners=[table_names.get(column.table)] if column.table else [a for a in allowed if column.name in schemas[a]]
                    for owner in owners:
                        if owner in aliases:
                            unit=column_units[owner].get(column.name)
                            if unit: units.add(unit)
                if len(units)>1: raise ValueError('Arithmetic combines incompatible units. Confirm a conversion before combining these values.')
            cursor = connection.execute(validated)
            rows = cursor.fetchmany(201)
            from datetime import date, datetime, time
            from decimal import Decimal
            def json_value(value):
                if isinstance(value,(date,datetime,time)): return value.isoformat()
                if isinstance(value,Decimal): return str(value)
                return value
            rows=[tuple(json_value(value) for value in row) for row in rows]
            return {'sql':validated,'columns':[item[0] for item in cursor.description],
                    'rows':rows[:200],'row_count':min(200,len(rows)),'truncated':len(rows)>200,'engine':'duckdb'}
        if plan.get('mode')=='compare':
            queries = plan.get('queries', {})
            if set(queries)!=set(aliases): raise ValueError('A comparison must calculate every requested table separately.')
            return {'comparisons':[{'filename':aliases[alias]['filename'], **run(query,{alias:schemas[alias]},[alias])} for alias,query in queries.items()], 'engine':'duckdb'}, missing
        sql = plan.get('sql')
        return run(sql, schemas, aliases.keys()), missing
    finally: connection.close()
