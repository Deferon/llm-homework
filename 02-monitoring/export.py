"""Чтение фактических наблюдений с сервера для автономного просмотра."""
from main import *
rows=[json.loads(i) for i in (ROOT/'опыты.jsonl').read_text('utf-8').splitlines()]
ids={x['trace'] for x in rows}
cursor=None
found=[]
for _ in range(10):
    page=lf.api.observations.get_many(limit=100,cursor=cursor,fields='core,basic,usage,io,model,prompt,metrics,trace_context')
    for s in page.data:
        if s.trace_id in ids and s.type=='GENERATION':
            found.append({k:(str(getattr(s,k)) if k=='start_time' else getattr(s,k)) for k in
                ('trace_id','name','type','user_id','session_id','input','output','model','usage_details','prompt_version','latency','tags','start_time')})
    cursor=page.meta.cursor
    if not cursor:break
print(len(found),list(found[0]),found[0].get('tags'),found[0].get('user_id'))
for row in found:
    if isinstance(row['input'],str): row['input']=json.loads(row['input'])
save('наблюдения.json',found)
