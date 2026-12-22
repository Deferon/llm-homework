"""Перенос выбранной инструкции на независимую связку LM Studio и Qwen3 14B."""
from main import *
def transfer():
    _,_,test=data()
    selected=json.loads((ROOT/'heavy.json').read_text('utf-8'))['prompt']
    original='Solve the problem and provide the answer in the correct format.'
    report=[]
    for label,instruction in [('выбранная',selected),('проверка','Solve the mathematical problem. Carefully check units and integer constraints. Return only the final integer between 0 and 999.')]:
        for idx,example in enumerate(test):
            t=time.perf_counter()
            result=httpx.post('http://127.0.0.1:1234/v1/chat/completions',json=dict(model='ibym-agent',temperature=0,max_tokens=20,
                messages=[dict(role='system',content=instruction),dict(role='user',content=example.problem+'\nOutput only one integer from 0 to 999. /no_think')]),trust_env=False,timeout=100)
            result.raise_for_status()
            output=result.json()['choices'][0]['message']['content'].split('</think>')[-1].strip()
            report.append(dict(label=label,instruction=instruction,index=idx,answer=output,target=example.answer,seconds=time.perf_counter()-t,correct=output.isdigit() and int(output)==example.answer))
        (ROOT/'перенос.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(label,sum(x['correct'] for x in report if x['label']==label))
if __name__=='__main__':transfer()
