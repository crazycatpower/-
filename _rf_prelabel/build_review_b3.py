import json, os, sys, collections
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here); os.chdir(root)
sys.path.insert(0, here); from judge_b3 import J, I, B, C
rows = json.load(open('_rf_prelabel/batch3_index.json', encoding='utf-8'))


def rel(p):
    full = p if p.startswith('/') else os.path.join(root, 'external_data/fall_prevention_sources', p)
    return os.path.relpath(full, root).replace('\\', '/')


def srcid(r):
    if r['pool'].startswith('官方PDF'):
        return {'官方PDF_01': 'off_ntpc_fall_prevent', '官方PDF_03': 'off_kcg_hazard', '官方PDF_04': 'off_kcg_manual'}[r['pool']]
    return r['path'].split('/')[-2]


def rec(i):
    if i not in J: return '不收'
    return '建議收' if J[i][1] in ('中', '高') else '待確認'


O = {'建議收': 0, '待確認': 1, '不收': 2}
wb = Workbook(); ws = wb.active; ws.title = '審核清單'
hdr = ['編號', '縮圖', '建議', '原 PDF 說明（先前標註）', '合規', '項次編號', '檢查項目（item 全文）', '缺失描述（result 全文）',
       '我看到什麼（判斷理由）', '為何這樣判', '信心', '需要你確認的地方', '你的決定', '改成（項次與缺失全文）', '備註', '來源資料集', '原始類別', '圖檔路徑']
ws.append(hdr); F = 'Arial'; thin = Side(style='thin', color='BFBFBF')
for c in ws[1]:
    c.font = Font(name=F, bold=True, color='FFFFFF'); c.fill = PatternFill('solid', start_color='1F4E78')
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
for i, w in enumerate([6, 24, 10, 30, 8, 8, 26, 26, 42, 40, 6, 34, 10, 30, 22, 18, 10, 40]):
    ws.column_dimensions[chr(65 + i)].width = w
fills = {'建議收': 'E5F4E4', '待確認': 'F9EEDA', '不收': 'F0EFEC'}
os.makedirs('_rf_prelabel/thumbs', exist_ok=True)
rows.sort(key=lambda r: (O[rec(r['id'])], r['id']))
for n, r in enumerate(rows, start=2):
    i = r['id']; rc = rec(i)
    if i in J:
        code, conf, why, note = J[i]
        if code == '合規':
            vals = ['合規', '', '', '', why, B['合規'], conf, C['合規']]
        else:
            key = '1.01' if code == '1.01b' else code
            it, rs = I[code]
            vals = ['違規', key, it, rs, why, B[code], conf, C.get(key, '① 高度或情境是否如我所述')]
    else:
        note = ''
        vals = ['—', '', '', '', '', '先前已標 N，這次重看仍不建議收（疊圖、特寫、與 1.01–1.08 無關、太小或看不出缺失）。', '—', '']
    ws.append([i, None, rc, r['note'], *vals, '', '', note, srcid(r), 'PDF 抽圖', rel(r['path'])])
    im = Image.open(os.path.join(root, rel(r['path']))).convert('RGB'); im.thumbnail((160, 160))
    tp = f'_rf_prelabel/thumbs/b3_{i:03d}.jpg'; im.save(tp, quality=85)
    ws.add_image(XLImage(tp), f'B{n}'); ws.row_dimensions[n].height = 125
    for c in ws[n]:
        c.font = Font(name=F, size=10); c.alignment = Alignment(wrap_text=True, vertical='top')
        c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
    for col in 'ACDEFKO': ws[f'{col}{n}'].fill = PatternFill('solid', start_color=fills[rc])
    for col in 'MN': ws[f'{col}{n}'].fill = PatternFill('solid', start_color='FFF2CC')
ws.freeze_panes = 'C2'; ws.auto_filter.ref = f'A1:R{ws.max_row}'
dv = DataValidation(type='list', formula1='"同意,修改,不收"', allow_blank=True); ws.add_data_validation(dv); dv.add(f'M2:M{ws.max_row}')
cnt = collections.Counter((rec(r['id']), J[r['id']][0] if r['id'] in J else '—') for r in rows)
g = wb.create_sheet('說明', 0)
L = [('第三批預標審核表（2026-12-01）', True),
     ('來源：已下載、已抽圖，但先前標 N 的圖（官方PDF 三份、gov_tp_fall_prevent 等 v11 來源、v12 抽圖的三個資料夾）。先依原備註濾掉卡通、示意圖、疊圖、浮水印與你決定不用的，剩 157 張重看。', False),
     ('當時標 N 多半是因為「不是違規」或「不是 1.01–1.08」，所以這批以合規圖和稀有項次（1.05、1.06、1.07）為主。', False), ('', False),
     ('怎麼審（同前兩批）', True), ('看綠底「建議收」與黃底「待確認」，在「你的決定」選 同意／修改／不收；沒填就不收。', False),
     ('第 4 欄是先前寫在抽圖清單的說明，可對照。', False), ('', False), ('統計', True)]
for (a, b), v in sorted(cnt.items()): L.append((f'{a}｜{b}：{v} 張', False))
L += [('', False), ('要特別看的', True),
      ('• 1.06 的 7 張都來自台北勞檢處簡報的「起重機吊掛搭乘設備」危險示例，畫面本身不一定看得出違規，要你決定這類要不要一律標 1.06。', False),
      ('• 第 79、80 張是美國 WA FACE 案例（鋼構邊緣無網 vs 有網加防墜器），用台灣規則判。', False)]
for t, b in L:
    g.append([t]); g.cell(g.max_row, 1).font = Font(name=F, bold=b, size=12 if b else 11)
g.column_dimensions['A'].width = 140
wb.save('_rf_prelabel/預標審核_batch3.xlsx'); print(cnt)
