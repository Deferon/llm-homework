"""Сохранение абзацев и строк таблиц. Каждый чанк принадлежит одной странице."""
from common import *
import unicodedata,sys
def fixtures():
    from docx import Document
    d=ROOT/'данные'
    d.mkdir(exist_ok=True)
    for i in [1,2]:
        doc=Document()
        doc.add_heading('Лабораторный график',0)
        if i==1:
            for x in ['Получить задание','Проверить ответ','Показать журнал']:doc.add_paragraph(x,style='List Number')
        else:
            t=doc.add_table(rows=0,cols=2)
            for x,y in [('Тема','День'),('Поиск','Вторник'),('Фильтры','Среда')]:
                a,b=t.add_row().cells
                a.text=x
                b.text=y
        doc.save(d/('список.docx' if i==1 else 'таблица.docx'))
    (d/'текст.txt').write_text('Нор-\nмализация   про\u00adбелов.\r\nВторой абзац.',encoding='utf-8')
def clean(text):
    text=unicodedata.normalize('NFKC',text).replace('\r\n','\n').replace('\r','\n')
    text=re.sub('[\u00ad\ufffd\x00]','',text)
    text=re.sub(r'(?<=[а-яёa-z])-\s*\n\s*(?=[а-яёa-z])','',text)
    return re.sub(r'\n{3,}','\n\n',re.sub(r'[^\S\n]+',' ',text)).strip()
def load_document(path):
    p=Path(path)
    match p.suffix.lower():
        case '.pdf':
            from pypdf import PdfReader
            pages=[a.extract_text() or '' for a in PdfReader(p).pages]
        case '.docx':
            from docx import Document
            from docx.table import Table
            paragraphs=[]
            for part in Document(p).iter_inner_content():
                if isinstance(part,Table): paragraphs.extend(' | '.join(c.text for c in r.cells) for r in part.rows)
                else:paragraphs.append(part.text)
            pages=['\n'.join(paragraphs)]
        case '.txt': pages=[p.read_text(encoding='utf-8-sig')]
        case _:raise ValueError(p.suffix)
    return [dict(source=p.name,page=i,text=clean(text)) for i,text in enumerate(pages,1)]
def split(page,size=750,overlap=120):
    assert 0<=overlap<size
    for start in range(0,len(page['text']),size-overlap):
        yield {**page,'offset':start,'text':page['text'][start:start+size]}
        if start+size>=len(page['text']):break
def run():
    old='--baseline' in sys.argv
    if not old:fixtures()
    pdfs=sorted((ROOT/'local-pdf').glob('*.pdf'))
    if len(pdfs)!=3:
        raise SystemExit('Для новых измерений поместите три PDF в local-pdf. Для анализа сохранённых замеров запустите analysis.py.')
    files=pdfs+sorted((ROOT/'данные').glob('*'))
    rows=[]
    chunks=[]
    for p in files:
        start=time.perf_counter()
        if old:
            if p.suffix=='.pdf':
                from unstructured.partition.pdf import partition_pdf
                items=partition_pdf(filename=str(p),strategy='fast')
            elif p.suffix=='.docx':
                from unstructured.partition.docx import partition_docx
                items=partition_docx(filename=str(p))
            else:
                from unstructured.partition.text import partition_text
                items=partition_text(filename=str(p),encoding='utf-8')
            pages=[dict(text=str(item)) for item in items]
        else:
            pages=load_document(p)
            chunks.extend(x for page in pages for x in split(page))
        text='\n'.join(page['text'] for page in pages)
        rows.append(dict(file=p.name,ms=round(1000*(time.perf_counter()-start),1),n=len(text),empty=sum(not x['text'] for x in pages),sample=text[:210]))
        save('unstructured.json' if old else 'парсинг.json',rows)
        print(p.name,len(text))
    if not old:
        assert len(files)==6 and any('Нормализация пробелов' in x['text'] for x in chunks)
        assert all(len(x['text'])<=750 for x in chunks)
        save('фрагменты.json',chunks)
if __name__=='__main__':run()
