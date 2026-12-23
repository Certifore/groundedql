import csv,json,hashlib,io,time,contextlib,zipfile,collections,sys
from pathlib import Path
from groq_client import Pause
from bird_minidev import rows_match
from groundedql import QueryAgent

def evaluate(cases,client,engine,schemas,folder,fingerprint):
    checkpoint=folder/'checkpoint.json'
    resume=checkpoint
    records={}
    if resume.exists():
        saved=json.loads(resume.read_text())
        if saved['fingerprint']!=fingerprint:
            raise RuntimeError('Checkpoint belongs to another model, dataset or source version. Remove the uploaded checkpoint or restore its settings.')
        records={r['question_id']:r for r in saved['results'] if r['question_id'] in {x['question_id'] for x in cases}}
    def save():
        state={'fingerprint':fingerprint,'model':client.model,'planned':len(cases),
               'results':list(records.values())}
        tmp=folder/'checkpoint.tmp'
        tmp.write_text(json.dumps(state,default=str))
        tmp.replace(checkpoint)
    save()
    agents={}
    print('Resuming with',len(records),'completed questions.',flush=True)
    try:
        for row in cases:
            uid=row['question_id'];db=row['db_id']
            if uid in records:continue
            result=dict(question_id=uid,db_id=db,question=row['question'],difficulty=row.get('difficulty',''))
            prompt=row['question']+('\n\nEvidence: '+row['evidence'] if row.get('evidence') else '')
            if db not in agents:
                print('Preparing',db,flush=True)
                with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
                    agents[db]=QueryAgent(engine=engine,schema_path=str(schemas/db/'schema.yaml'),llm=client)
            agent=agents[db]
            calls,tokens=client.calls,client.tokens
            started=time.monotonic()
            try:
                with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
                    actual=agent.ask(prompt)
                result['agent_seconds']=round(time.monotonic()-started,2)
                result['sql']=actual.get('sql','')
                result['parameters']=actual.get('params',{})
                result['pipeline']=(actual.get('meta') or {}).get('pipeline','')
                if actual.get('error'):
                    result.update(status='agent_error',error=str(actual['error'])[:1200])
                else:
                    rows=[tuple(r.values()) for r in actual['rows']]
                    result['actual_rows']=len(rows)
                    try:
                        with engine.connect() as conn:
                            # Raw driver cursor, no parameter substitution in reference SQL.
                            with conn.connection.cursor() as cur:
                                cur.execute(row['SQL'])
                                gold=cur.fetchall()
                        result['reference_rows']=len(gold)
                        result['status']='correct' if rows_match(gold,rows) else 'wrong'
                    except Exception as exc:
                        result.update(status='reference_error',error=str(exc)[:400])
            except Exception as exc:
                result.update(status='agent_error',error=str(exc)[:600])
            result.update(calls=client.calls-calls,tokens=client.tokens-tokens)
            records[uid]=result
            save()
            if len(records)%5==0 or len(records)==1:
                print(f"{len(records)}/{len(cases)} complete • {sum(r['status']=='correct' for r in records.values())} correct • {client.calls} requests this session",flush=True)
    except (Pause,KeyboardInterrupt) as exc:
        print('Paused.',str(exc) or 'Interrupted by user.',flush=True)
    finally:
        save()
    return list(records.values())

def export_results(folder):
    checkpoint=folder/'checkpoint.json'
    state=json.loads(checkpoint.read_text())
    rows=state['results']
    counts=collections.Counter(r['status'] for r in rows)
    n=state['planned']
    summary={'model':state['model'],'planned':n,'processed':len(rows),'remaining':n-len(rows),
             'correct':counts['correct'],'fraction_of_target_set':counts['correct']/n,'counts':dict(counts),
             'per_database':{d:dict(collections.Counter(r['status'] for r in rows if r['db_id']==d)) for d in sorted({r['db_id'] for r in rows})},
             'recorded_tokens':sum(r['tokens'] for r in rows),'recorded_requests':sum(r['calls'] for r in rows)}
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    with (folder/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['question_id','db_id','difficulty','status','question','sql','parameters','pipeline','actual_rows','reference_rows','calls','tokens','agent_seconds','error'])
        writer.writeheader()
        for r in rows:
            writer.writerow({k:("'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v) for k,v in r.items()})
    print(json.dumps(summary,indent=2))
    return summary
