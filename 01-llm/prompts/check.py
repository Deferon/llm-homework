"""Контрольный опыт без жёсткого ограничения в 68 токенов. Проверка приоритета в коде."""
from main import *
def priority(s):
    return 'urgent' if re.search(r'\bсрочно\b',s,re.I) else 'normal'
def check():
    source=[json.loads(line) for line in (ROOT/'опыты.jsonl').read_text('utf-8').splitlines()]
    extra=[]
    for x in source:
        if x['test']=='контекст' and int(x['case'].split('-')[1])<=500:
            msgs=x['request']['messages']
            row=generate(msgs[-1]['content'].removesuffix(' /no_think')+' Ответь одним предложением.',temp=0,limit=220,history=msgs[:-1])
            extra.append(dict(case=x['case'],**row))
    save('контроль-длины.json',extra)
    tests=[]
    for q in inputs+['Доставьте 1 лампу как можно быстрее!','Обычный заказ на 3 книги. СРОЧНО.']:
        row=generate(q,instruction,limit=130,response_format=schema(Extended))
        extracted=Extended.model_validate_json(row['answer'])
        tests.append(dict(q=q,model=extracted.priority,code=priority(q),reply=extracted.model_dump()))
    save('приоритет.json',tests)
    out=[]
    for level in [1,2]:
        def fail(options):
            if options.get('response_format',{}).get('type') in ['json_schema','json_object'][:level]:
                raise NotImplementedError('Имитация неподдерживаемого формата')
            return generate(inputs[0],instruction+' Верни только JSON '+json.dumps(Record.model_json_schema()),limit=160,**options)['answer']
        out.append(fallback(fail,schema(),Record))
    save('тест-отказа.json',out)
if __name__=='__main__':check()
