"""Три повторения через Transformers с регистрацией первого сгенерированного токена."""
from common import *
import torch,psutil
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(6)
t=time.perf_counter()
tok=AutoTokenizer.from_pretrained(LAB,local_files_only=True)
llm=AutoModelForCausalLM.from_pretrained(LAB,local_files_only=True,dtype=torch.float32)
llm.eval()
load=time.perf_counter()-t
query=json.loads((ROOT/'запросы.json').read_text('utf-8'))['short']+' /no_think'
tokens=tok.apply_chat_template([dict(role='user',content=query)],add_generation_prompt=True,return_tensors='pt')
class Watch:
    def __init__(self):self.stamps=[]
    def put(self,value):self.stamps.append(time.perf_counter())
    def end(self):pass
rows=[]
for _ in range(3):
    timer=Watch()
    t=time.perf_counter()
    with torch.inference_mode():
        out=llm.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),do_sample=False,max_new_tokens=72,streamer=timer)
    end=time.perf_counter()
    ids=out[0,len(tokens[0]):]
    rows.append(dict(seconds=end-t,ttft=timer.stamps[1]-t,tps=(len(ids)-1)/(end-timer.stamps[1]),
        prompt_tokens=tokens.shape[1],tokens=len(ids),text=tok.decode(ids,skip_special_tokens=True)))
save('Transformers.json',dict(runs=rows,load=load,bytes=(LAB/'model.safetensors').stat().st_size,
    rss_MiB=psutil.Process().memory_info().rss/2**20))
print(load,[round(v['tps'],2) for v in rows])
