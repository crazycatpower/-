import json, os, sys
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
sys.path.insert(0, '_rf_prelabel'); from judge_b2 import J, I, CHECK
rows = json.load(open('_rf_prelabel/batch2_index.json', encoding='utf-8'))
NAMES={'rf_mobscaf':['Missing Guardrail','mobile_scaffold_no_outtrigger','mobile_scaffold_outtrigger','worker_with_helmet','worker_without_helmet'],
 'rf_ladder':['ladder_safe','ladder_unsafe'],'rf_mks':['Guardrail','Suspension_scaffold','human','safety-harness']}
COL={'Missing Guardrail':'red','mobile_scaffold_no_outtrigger':'magenta','mobile_scaffold_outtrigger':'cyan','ladder_safe':'lime','ladder_unsafe':'red',
 'Guardrail':'lime','Suspension_scaffold':'cyan','human':'yellow','safety-harness':'orange'}
def rec_of(code, conf):
    if code == 'X': return '不收'
    if code == 'dup': return '重複，不收'
    return '建議收' if conf in ('中', '高') else '待確認'
ORDER = {'建議收': 0, '待確認': 1, '重複，不收': 2, '不收': 3}
wb = Workbook(); ws = wb.active; ws.title = '審核清單'
hdr = ['編號','縮圖（框＝原資料集標註）','建議','原資料集分組','合規','項次編號','檢查項目（item 全文）','缺失描述（result 全文）',
       '我看到什麼（判斷理由）','為何這樣判','信心','需要你確認的地方','你的決定','改成（項次與缺失全文）','備註','來源資料集','原始類別','圖檔路徑']
ws.append(hdr); F='Arial'
for c in ws[1]:
    c.font=Font(name=F,bold=True,color='FFFFFF'); c.fill=PatternFill('solid',start_color='1F4E78'); c.alignment=Alignment(wrap_text=True,vertical='center',horizontal='center')
for i,w in enumerate([6,24,10,18,8,8,26,26,42,40,6,34,10,30,22,12,22,40]): ws.column_dimensions[chr(65+i)].width=w
thin=Side(style='thin',color='BFBFBF')
fills={'建議收':'E5F4E4','待確認':'F9EEDA','重複，不收':'F0EFEC','不收':'F0EFEC'}
os.makedirs('_rf_prelabel/thumbs',exist_ok=True)
rows.sort(key=lambda r:(ORDER[rec_of(*J[r['id']][:2])], r['id']))
for n,r in enumerate(rows,start=2):
    code,conf,why,basis,note = J[r['id']]; rec = rec_of(code,conf)
    if code in I: comp,cd,it,rs = '違規',code,*I[code]
    elif code=='合規': comp,cd,it,rs = '合規','','',''
    else: comp,cd,it,rs = '—','','',''
    ws.append([r['id'],None,rec,r['group'],comp,cd,it,rs,why,basis,conf if rec in('建議收','待確認') else '—',
               CHECK.get(code,'') if rec in('建議收','待確認') else '','','',note,r['dataset'],', '.join(r['classes']),r['image']])
    im=Image.open(r['image']).convert('RGB');W,H=im.size;d=ImageDraw.Draw(im)
    for l in open(r['label']):
        p=l.split()
        if not p: continue
        c=NAMES[r['dataset']][int(p[0])]
        if c not in COL: continue
        x,y,w,h=map(float,p[1:5]); d.rectangle([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H],outline=COL[c],width=5)
    im.thumbnail((160,160)); tp=f'_rf_prelabel/thumbs/b2_{r["id"]:03d}.jpg'; im.save(tp,quality=85)
    ws.add_image(XLImage(tp),f'B{n}'); ws.row_dimensions[n].height=125
    for c in ws[n]:
        c.font=Font(name=F,size=10); c.alignment=Alignment(wrap_text=True,vertical='top'); c.border=Border(top=thin,bottom=thin,left=thin,right=thin)
    for col in 'ACDEFKO': ws[f'{col}{n}'].fill=PatternFill('solid',start_color=fills[rec])
    for col in 'MN': ws[f'{col}{n}'].fill=PatternFill('solid',start_color='FFF2CC')
ws.freeze_panes='C2'; ws.auto_filter.ref=f'A1:R{ws.max_row}'
dv=DataValidation(type='list',formula1='"同意,修改,不收"',allow_blank=True); ws.add_data_validation(dv); dv.add(f'M2:M{ws.max_row}')
import collections
cnt=collections.Counter((rec_of(*J[r['id']][:2]), J[r['id']][0]) for r in rows)
g=wb.create_sheet('說明')
L=[('第二批預標審核表（2026-12-01）',True),
 ('目的：補合規圖，並順便看 rf_mks。來源都是已下載的 Roboflow 資料集（CC BY 4.0），共抽 80 張。',False),('',False),
 ('怎麼審（和第一批相同）',True),
 ('1. 看綠底「建議收」與黃底「待確認」，在「你的決定」選 同意／修改／不收；沒填就不收。',False),
 ('2. 選「修改」時在「改成」寫完整答案，例如：合規　或　1.04 於高差超過1.5公尺以上之場所作業，未設置符合規定之安全上下設備',False),
 ('3. 框是原資料集的標註，只供審圖；放進資料集用的是「圖檔路徑」的原圖，不畫框。',False),('',False),
 ('這批的結論',True),
 ('• rf_mks（第 1–48 張）全部不收：多為 shutterstock／iStock／Adobe Stock 圖庫照與新聞或影片截圖，有版權浮水印，還被加了旋轉與雜點；主體是吊籠，不在 1.01–1.08 範圍。整個 rf_mks 建議放棄。',False),
 ('• rf_ladder 的「ladder_safe」不等於合規：16 張裡只有 5 張是低處作業的合規圖，另有 7 張其實是 2 m 以上在梯上作業（1.02），第 68 張還把梯子架在挖土機鏟斗裡。',False),
 ('• rf_mobscaf 這組幾乎都是人員「攀爬施工架框架」的擺拍，正好是 1.04（未設置符合規定之安全上下設備）的例子；同一場景只挑 5 張。另有 2 張附護欄與內建爬梯的鋁合金施工架塔，可當合規圖。',False),
 ('• 合規圖這批只找到 7 張，比例問題還沒解決，下一步要找真正的合規來源。',False),('',False),
 ('統計',True)]
for (rec,code),v in sorted(cnt.items()): L.append((f'{rec}｜{code if code not in ("X","dup") else "—"}：{v} 張',False))
for t,b in L:
    g.append([t]); g.cell(g.max_row,1).font=Font(name=F,bold=b,size=12 if b else 11)
g.column_dimensions['A'].width=140; wb.move_sheet('說明',offset=-1)
wb.save('_rf_prelabel/預標審核_batch2.xlsx'); print(cnt)
