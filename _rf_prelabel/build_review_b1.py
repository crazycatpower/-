# 第一批預標審核表：rf_mobscaf「Missing Guardrail」76 張 + rf_ladder「ladder_unsafe」48 張
import json, os, io
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw

os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
rows = json.load(open('_rf_prelabel/batch1_index.json', encoding='utf-8'))
LJ = json.load(open('_rf_prelabel/ladder_judge_b1.json', encoding='utf-8'))
ITEM102='於高差2公尺以上之處所進行作業時'; RES102='未以架設施工架等方法設置工作臺（工作臺應低於施工架立柱頂點1公尺以上）'
ITEM104='於高差超過1.5公尺以上之場所作業'; RES104='未設置符合規定之安全上下設備'
BASIS={'1.02':'作業位置（腳下）高差 2 公尺以上，應搭設施工架、設置工作臺或使用高空工作車；站在梯子上作業等於沒有工作臺 → 1.02。',
 '1.04':'合梯不得當作二工作面之上下設備使用（職安設施規則第 230 條）；高差超過 1.5 公尺卻用合梯或未固定的移動梯上下 → 1.04「未設置符合規定之安全上下設備」。',
 'X':'梯上作業姿勢不當（站頂板、探身、跨坐）違反第 230 條，但腳下未達 2 公尺、也不是在兩個工作面之間上下，不屬於 1.01–1.08 任一項。'}
CHECK={'1.02':'① 腳下高度是否確實 ≥2 m（以人身高約 1.7 m 估算）② 未達 2 m 就改「不收」',
 '1.04':'① 是否真的是要上到另一個工作面 ② 高差是否超過 1.5 m',
 'X':''}

ITEM101 = '於高差2公尺以上之工作場所邊緣及開口部分，'
RES101 = '未設置符合規定之護欄、護蓋、安全網'

S = {}
for i in [1,2,6,9,10,11,14,24,25,34,35,38,41,43,50,53,54,55,58,65,68,70,71,72,75]: S[i] = 'A'
for i in [5,7,12,16,17,22,27,37,47,49,59,61,67,69,76]: S[i] = 'A2'
for i in [3,4,8,13,15,19,20,21,23,28,31,32,33,36,39,44,45,48,52,56,57,60,62,66,73,74]: S[i] = 'B'
for i in [18,26,29,30,40,42,46,51,63,64]: S[i] = 'C'
for i in range(77, 125): S[i] = 'L'
KEEP = {1: 'A', 34: 'A', 68: 'A', 3: 'B', 21: 'B', 73: 'B', 18: 'C', 40: 'C'}

SCENE = {
 'A': dict(name='A 室內兩層移動式施工架，頂層無護欄（無人）',
   comp='違規', item=ITEM101, res=RES101, conf='中',
   why='兩層框式施工架（每層約 1.7 m，頂層踏板約 3.4 m）。紅框處頂層踏板四周只有立柱與交叉拉桿，看不到上欄杆、中欄杆或腳趾板，踏板邊緣是開放的。',
   basis='工作臺離地超過 2 公尺，邊緣應設護欄（上欄杆 90 cm 以上、中欄杆、腳趾板）；此處完全沒有，對應 1.01「邊緣及開口部分未設置護欄、護蓋、安全網」，而不是 1.08「護欄高度不符」。',
   check='① 頂層高度是否確實 ≥2 m（以兩層框架估算）② 現場無人作業時，你的標註慣例是否仍判違規'),
 'A2': dict(name='A2 室內窄型移動式施工架，遠景',
   comp='（不建議收）', item='', res='', conf='—',
   why='與 A 同一場地的遠景，施工架只佔畫面一小塊，頂部平台在縮圖上難以辨識。',
   basis='主體太小，模型學不到護欄細節；且與 A 場景重複。',
   check='若想收，請挑一張平台清楚的再判'),
 'B': dict(name='B 屋頂單層移動式施工架，人員站在無護欄平台上',
   comp='違規', item=ITEM101, res=RES101, conf='低',
   why='人員站在單層移動式施工架頂部踏板上，紅框處踏板四周沒有護欄（部分照片只有一側扶手）。人員也看不出有配掛安全帶。',
   basis='若平台高度 ≥2 m，邊緣未設護欄對應 1.01。但單層框架約 1.6–1.9 m，可能未達 2 m，所以信心低。',
   check='① 平台高度是否 ≥2 m；未達 2 m 時改判合規或不收 ② 若你認為應判「未配掛安全帶之防墜設施」，請改 result'),
 'C': dict(name='C 屋頂移動式施工架，一側有欄杆、一側開放',
   comp='違規', item=ITEM101, res=RES101, conf='中',
   why='平台後側／一側有上欄杆與中欄杆，但紅框標的那一側（靠樹叢或前方）沒有任何欄杆，人員站在開放邊旁。',
   basis='護欄不是高度不足，而是整側缺設，屬「邊緣未設置護欄」→ 1.01；若你的慣例把「護欄不完整」歸 1.08，請改。',
   check='① 平台高度是否 ≥2 m ② 缺一側護欄要歸 1.01 還是 1.08'),
 'L': dict(name='L 梯上作業（ladder_unsafe）',
   comp='（不建議收）', item='', res='', conf='—',
   why='人員站在合梯頂板或最上一兩階、跨坐、身體探出梯外等。多數是住宅或室內裝修，非營造工地；部分為圖庫照片（如第 85 張有 alamy 浮水印）。',
   basis='合梯使用不當屬職業安全衛生設施規則的合梯條文，不在 1.01–1.08 的範圍內；硬套 1.04（未設安全上下設備）會教錯模型。',
   check='若之後要新增「合梯」項次再回頭用；圖庫照另需確認授權'),
}

wb = Workbook()
ws = wb.active; ws.title = '審核清單'
hdr = ['編號','縮圖（紅框＝原資料集標的物件）','建議','場景','合規','項次編號','檢查項目（item 全文）','缺失描述（result 全文）',
       '我看到什麼（判斷理由）','為何對應此項次','信心','需要你確認的地方','你的決定','改成（項次與缺失全文）','備註','來源資料集','原始類別','圖檔路徑']
ws.append(hdr)
F = 'Arial'
hf = PatternFill('solid', start_color='1F4E78'); thin = Side(style='thin', color='BFBFBF')
for c in ws[1]:
    c.font = Font(name=F, bold=True, color='FFFFFF'); c.fill = hf
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
widths = [6,24,10,22,8,8,26,26,40,40,6,34,10,30,20,12,16,40]
for i,w in enumerate(widths): ws.column_dimensions[chr(65+i)].width = w

def order(r):
    i = r['id']
    if S[i]=='L':
        c,cf,_,_ = LJ[str(i)]
        return ((0 if cf in ('中','高') else 1) if c!='X' else 2, 9, i)
    return (0 if i in KEEP else 2, ['A','B','C','A2','L'].index(S[i]), i)
names = {'rf_mobscaf':['Missing Guardrail','mobile_scaffold_no_outtrigger','mobile_scaffold_outtrigger','worker_with_helmet','worker_without_helmet'],'rf_ladder':['ladder_safe','ladder_unsafe']}
os.makedirs('_rf_prelabel/thumbs', exist_ok=True)
keepfill = PatternFill('solid', start_color='E5F4E4'); dupfill = PatternFill('solid', start_color='F0EFEC')
inputfill = PatternFill('solid', start_color='FFF2CC')
for n, r in enumerate(sorted(rows, key=order), start=2):
    i = r['id']; sc = SCENE[S[i]]
    if i in KEEP: rec = '建議收'
    elif S[i] in ('A','B','C'): rec = '重複，不收'
    else: rec = '不適用'
    note = ''
    if rec == '重複，不收': note = f'與場景 {S[i]} 的代表圖（第 {", ".join(str(k) for k,v in KEEP.items() if v==S[i])} 張）同場地同構圖'
    if i == 85: note = '圖庫照（alamy 浮水印）'
    comp = sc['comp'] if rec == '建議收' else ('（同場景，不收）' if rec=='重複，不收' else sc['comp'])
    code = '1.01' if (rec=='建議收' and sc['item']) else ''
    vals = [sc['item'] if rec=='建議收' else '', sc['res'] if rec=='建議收' else '', sc['why'], sc['basis'],
            sc['conf'] if rec=='建議收' else '—', sc['check'] if rec=='建議收' else '']
    if S[i] == 'L':
        c, cf, h, why = LJ[str(i)]
        if c == 'X':
            rec, comp, code = '不在範圍', '不屬 1.01–1.08', ''
            vals = ['', '', why + f'（腳下高度估 {h}）', BASIS['X'], '—', '']
        else:
            rec = '建議收' if cf in ('中','高') else '待確認'
            comp, code = '違規', c
            it, rs = (ITEM102, RES102) if c == '1.02' else (ITEM104, RES104)
            vals = [it, rs, why + f'（腳下高度估 {h}）', BASIS[c], cf, CHECK[c]]
    ws.append([i, None, rec, sc['name'], comp, code, *vals, '', '', note, r['dataset'], r['cls'], r['image']])
    # thumbnail with box
    im = Image.open(r['image']).convert('RGB'); W,H = im.size; d = ImageDraw.Draw(im)
    for l in open(r['label']):
        p = l.split()
        if p and names[r['dataset']][int(p[0])] == r['cls']:
            x,y,w,h = map(float,p[1:5]); d.rectangle([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H], outline='red', width=5)
    im.thumbnail((160,160)); tp = f'_rf_prelabel/thumbs/b1_{i:03d}.jpg'; im.save(tp, quality=85)
    xi = XLImage(tp); ws.add_image(xi, f'B{n}')
    ws.row_dimensions[n].height = 125
    fill = keepfill if rec=='建議收' else (PatternFill('solid', start_color='F9EEDA') if rec=='待確認' else dupfill)
    for c in ws[n]:
        c.font = Font(name=F, size=10); c.alignment = Alignment(wrap_text=True, vertical='top')
        c.border = Border(top=thin,bottom=thin,left=thin,right=thin)
    for col in 'ACDEFKO': ws[f'{col}{n}'].fill = fill
    for col in 'MN': ws[f'{col}{n}'].fill = inputfill
ws.freeze_panes = 'C2'
ws.auto_filter.ref = f'A1:R{ws.max_row}'
dv = DataValidation(type='list', formula1='"同意,修改,不收"', allow_blank=True)
ws.add_data_validation(dv); dv.add(f'M2:M{ws.max_row}')

g = wb.create_sheet('說明')
lines = [
 ('第一批預標審核表（2026-12-01）', True),
 ('來源：已下載但未做項次標註的兩個 Roboflow 資料集（CC BY 4.0）', False),
 ('　rf_mobscaf 的「Missing Guardrail」類別 76 張（全部）、rf_ladder 的「ladder_unsafe」類別 48 張（隨機）', False),
 ('', False),
 ('怎麼審', True),
 ('1. 先看綠底「建議收」與黃底「待確認」：在「你的決定」欄選 同意／修改／不收；選修改時在「改成」欄寫完整項次與缺失文字。', False),
 ('2. 灰底的列是我判定重複或不適用的，理由寫在「我看到什麼」「為何對應此項次」與「備註」欄，可以用篩選快速掃過。', False),
 ('3. 黃底欄位是給你填的，其他欄位是我的預標。', False),
 ('', False),
 ('這批的結論', True),
 ('• Missing Guardrail 76 張其實只有 3 個場景反覆拍攝（室內兩層移動式施工架、屋頂單層移動式施工架、屋頂一側開放），全收會讓同一場景過度重複，所以每個場景只挑 2–3 張不同角度。', False),
 ('• ladder_unsafe 逐張判：腳下 ≥2 m 在梯上作業 → 1.02（15 張）；用梯子爬上另一個工作面 → 1.04（5 張）；腳下未達 2 m 的姿勢不當 → 不屬 1.01–1.08（28 張，其中約 14 張是同一屋頂的擺拍）。', False),
 ('• 黃底「待確認」是信心低的 1.02／1.04，主要卡在高度或是否真的要上到另一層。多數是住宅或室內裝修照，不是營造工地，收不收由你決定。', False),
 ('• 原始圖已被 Roboflow 拉伸成 640×640，比例可能變形，判斷高度時要保守。', False),
 ('', False),
 ('場景與預標', True),
]
for k in ['A','B','C','A2','L']:
    sc = SCENE[k]; cnt = sum(1 for v in S.values() if v==k)
    lines.append((f'{sc["name"]}（{cnt} 張）→ {sc["comp"]} {sc["item"]}{sc["res"]}', False))
lines += [('', False), ('範例（填法）', True),
 ('第 21 張：你的決定＝修改；改成＝合規（平台約 1.8 m，未達 2 m）', False),
 ('', False), ('檔案', True),
 ('索引：_rf_prelabel/batch1_index.json；拼圖：_rf_prelabel/sheets/b1_sheet1–8.jpg；縮圖：_rf_prelabel/thumbs/', False)]
for t,b in lines:
    g.append([t]); g.cell(g.max_row,1).font = Font(name=F, bold=b, size=12 if b else 11)
g.column_dimensions['A'].width = 140
wb.move_sheet('說明', offset=-1)
wb.save('_rf_prelabel/預標審核_batch1.xlsx')
print('saved', ws.max_row-1)
