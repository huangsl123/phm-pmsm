#!/usr/bin/env python3
"""Build Chinese and English papers directly from the official PHM Word template."""
from __future__ import annotations
import re, shutil, zipfile
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag
from PIL import Image
try:
    import uno
    from com.sun.star.beans import PropertyValue
except ModuleNotFoundError:  # Allow the text-normalization helper to be imported without LibreOffice UNO.
    uno = None
    PropertyValue = None

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=ROOT/'template-word-phm-2026.docx'
SRC=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v7_crossvit_tuned_bilingual'
OUT=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v10_word_template_pm_explained'
FIGS=['fig1_content_preserved_larger_text.png','fig_crossvit_primary_ablation.png','fig_crossvit_semisupervised.png','crossvit_tuned_final_dual_domain.png','fig_crossvit_distill_confusion.png']

AUTHORS=[
('Shilang Huang','Department of Industrial Engineering','Tsinghua University','Beijing 100084, China','huangsl23@mails.tsinghua.edu.cn'),
('Zhenning Li','Department of Industrial Engineering','Tsinghua University','Beijing 100084, China','lizhenning@mail.tsinghua.edu.cn'),
('Ruiguan Lin','Department of Industrial Engineering','Tsinghua University','Beijing 100084, China','linruiguan@nuaa.edu.cn'),
('Ai He','Institute for Aero Engine','Tsinghua University','Beijing 100084, China','heai@mails.tsinghua.edu.cn')]

def pv(name,value):
    p=PropertyValue();p.Name=name;p.Value=value;return p

def naturalize(markup,lang):
    if lang=='en':
        replacements={
        'proposes and revalidates':'develops','The corrected CrossViT':'The CrossViT','the former implementation':'a pooled single-token design',
        'We first conduct':'We conduct','Without changing the distillation or replay strategies, we then expand data volume, model capacity, and the validation-only hyperparameter range.':'A validation-only search then evaluates data volume, model capacity, and method hyperparameters.',
        'The dataset is rebuilt from source TDMS files to eliminate capacity-dependent label codes, sparsely downsampled CSV input, post-window random splitting, and test-based selection found in the initial workflow.':'The data protocol uses raw TDMS currents, physical label alignment, split-before-windowing, and validation-only configuration selection.',
        'a corrected CrossViT':'a CrossViT','a corrected CrossViT with':'a CrossViT with','the corrected token-level CrossViT':'the token-level CrossViT',
        'Content-preserving version of the original CrossViT framework. All stages, modules, links, examples, and technical meaning are unchanged; only typography and spacing were improved in response to the reviewer.':'Overall framework of the time-frequency CrossViT and anti-forgetting transfer pipeline.',
        'The former implementation attended over length-one sequences after global pooling, forcing attention weights to one, and has been retired.':'Cross-attention is applied to the complete patch sequences before global pooling.',
        'Legacy CSV files are not model inputs.':'All model inputs are generated from the raw TDMS currents. Throughout the tables and text, each result written as x±y denotes the arithmetic mean x plus or minus the sample standard deviation y over the two independent random seeds 42 and 123. The ± term is a descriptive measure of run-to-run variability caused by stochastic initialization and optimization; it is not a confidence interval, measurement error, or accuracy tolerance. Because only two seeds are available, the reported standard deviation should be interpreted as an initial sensitivity indicator rather than a precise population-variance estimate.',
        'Expanded tuning':'Direction-specific configuration selection','expanded tuning':'direction-specific configuration selection',
        'Expanded-tuning':'Direction-specific','expanded-tuning':'direction-specific','Expanded search':'Configuration search',
        'without strategy changes':'using validation-only selection','changes neither':'uses the same',
        'We rebuilt a 15-class':'We construct a 15-class','corrected degenerate single-token CrossViT attention':'apply token-level CrossViT attention before pooling',
        'Without changing these strategies, fixed training-partition RMS normalization, increased data and model capacity, and broader validation search yield':'Direction-specific configurations using training-partition RMS normalization, up to 512 windows per class, and a 192-dimensional three-layer backbone yield',
        'the former implementation.':'the pooled single-token alternative.','former implementation':'pooled single-token alternative',
        'Corrected CrossViT backbone':'Token-Level CrossViT Backbone','Corrected':'Token-Level','corrected':'token-level',
        'Fig. 1. Content-preserving version of the original CrossViT framework. All stages, modules, links, examples, and technical meaning are unchanged; only typography and spacing were improved in response to the reviewer.':'Fig. 1. Overall framework of the time-frequency CrossViT and anti-forgetting transfer pipeline.',
        'rebuilt':'constructed'}
        forbidden=['revision','reviewer','previous version','initial submission','revalid','corrected','legacy','former implementation','old implementation','rebuilt']
    else:
        replacements={
        '提出并重新验证':'提出','修正后的CrossViT':'CrossViT','避免旧实现中单token注意力退化':'使时间与频谱信息在池化前充分交互',
        '本文首先在':'本文在','并进一步在不改变蒸馏/经验回放策略的前提下，仅依靠验证集扩大数据量、模型容量和超参数范围':'并采用仅基于验证集的方向专用参数选择确定数据量、模型容量和超参数',
        '我们从源TDMS文件重新构建数据链，消除初稿中容量相关标签编码、稀疏CSV降采样、重叠窗后随机切分以及测试集选模等有效性威胁。':'数据协议直接使用TDMS电流、物理标签对齐、先切分后窗口化以及仅验证集选模。',
        '修复CrossViT':'设计CrossViT','修正CrossViT':'CrossViT','修正token级CrossViT':'token级CrossViT',
        '初稿CrossViT总体框架的内容保留版。所有阶段、模块、连线、示例和技术含义不变，仅依据审稿意见增大字号、改善间距并重新导出。':'时频CrossViT诊断与抗遗忘迁移学习总体框架。',
        '旧实现在全局池化后对长度1序列做注意力，权重恒为1，已停用。':'交叉注意力在完整patch序列上执行，并在信息交互后进行全局池化。',
        '旧CSV不作为模型输入。':'模型输入均由TDMS电流生成。全文表格和正文中的x±y统一表示两个独立随机种子42和123所得结果的“算术均值x±样本标准差y”。其中，“±”用于描述随机初始化和随机优化造成的跨运行波动，不是置信区间、测量误差或准确率容许范围。由于仅采用两个随机种子，该样本标准差应视为随机性敏感程度的初步描述，而不是总体方差的精确估计。','扩大调参':'方向专用参数选择','扩大参数':'方向专用参数',
        '策略不变的方向专用参数选择':'方向专用参数选择','不改变蒸馏或经验回放的损失定义，也不改变标签映射和切分':'采用既定的蒸馏或经验回放目标、标签映射和数据切分',
        '本文从原始TDMS重新构建15类':'本文基于TDMS构建15类','修复CrossViT单token交叉注意力退化':'在CrossViT池化前执行token级交叉注意力'}
        replacements.update({
        '在策略不变且测试集隔离的条件下扩大验证调参范围，使三个方向的最终双域WDA均超过80%':'采用仅验证集的方向专用配置选择，使三个方向的最终双域WDA均超过80%',
        '在不改变策略的方向专用参数选择阶段，通过训练区固定RMS、增加样本量和模型容量、扩大验证超参数范围，三个方向两seed平均WDA分别达到':'方向专用配置采用训练区固定RMS、每类最多512个窗口和192维三层骨干网络，三个方向两seed平均WDA分别达到'})
        forbidden=['初稿','审稿','上一版','旧实现','此前版本','修正后','重新验证','修改说明','相较于']
    for a,b in replacements.items(): markup=markup.replace(a,b)
    markup=markup.replace('validation-only direction-specific configuration selection using validation-only selection','direction-specific configuration selection using only validation data')
    markup=markup.replace('仅基于验证集的方向专用参数选择确定数据量、模型容量和超参数','仅使用验证集选择方向专用的数据量、模型容量和超参数')
    low=markup.lower()
    hits=[w for w in forbidden if w.lower() in low]
    if hits: raise RuntimeError(f'{lang} revision-history language remains: {hits}')
    return markup

def connect():
    local=uno.getComponentContext(); resolver=local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver',local)
    ctx=resolver.resolve('uno:socket,host=localhost,port=2083;urp;StarOffice.ComponentContext')
    return ctx,ctx.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop',ctx)

def para(text,cursor,value,style,lang,center=False):
    cursor.gotoEnd(False); cursor.ParaStyleName=style
    if style=='equation':
        cursor.CharFontName='Times New Roman';cursor.CharFontNameAsian='Times New Roman';cursor.CharFontNameComplex='Times New Roman'
    if lang=='cn': cursor.CharFontNameAsian='SimSun'
    if center: cursor.ParaAdjust=3
    text.insertString(cursor,value,False); text.insertControlCharacter(cursor,0,False)

def section(doc,columns,name):
    text=doc.Text; root=text.createTextCursorByRange(text.End)
    sec=doc.createInstance('com.sun.star.text.TextSection'); sec.Name=name
    cols=doc.createInstance('com.sun.star.text.TextColumns'); cols.ColumnCount=columns
    if columns==2: cols.AutomaticDistance=1270
    sec.TextColumns=cols
    text.insertTextContent(root,sec,False)
    cur=text.createTextCursorByRange(sec.Anchor.Start); cur.gotoRange(sec.Anchor.End,True)
    return cur

def author_block(doc):
    text=doc.Text;sec=doc.TextSections.getByName('TextSection');sec.Anchor.String=''
    # The initial four-author paper uses two authors per row. Keep the template's
    # author region but make that region one-column so a borderless 2x2 grid has
    # the same visual order and width as the submitted author block.
    cols=doc.createInstance('com.sun.star.text.TextColumns');cols.ColumnCount=1;sec.TextColumns=cols
    cursor=text.createTextCursorByRange(sec.Anchor.Start);cursor.gotoRange(sec.Anchor.End,True)
    table=doc.createInstance('com.sun.star.text.TextTable');table.initialize(2,2);table.IsWidthRelative=True;table.RelativeWidth=100
    line=uno.createUnoStruct('com.sun.star.table.BorderLine2');line.Color=0;line.InnerLineWidth=0;line.OuterLineWidth=0;line.LineDistance=0;line.LineWidth=0
    border=uno.createUnoStruct('com.sun.star.table.TableBorder2')
    for k in ('TopLine','BottomLine','LeftLine','RightLine','HorizontalLine','VerticalLine'):setattr(border,k,line)
    for k in ('IsTopLineValid','IsBottomLineValid','IsLeftLineValid','IsRightLineValid','IsHorizontalLineValid','IsVerticalLineValid'):setattr(border,k,True)
    table.TableBorder2=border;text.insertTextContent(cursor,table,False)
    for idx,(name,l1,l2,l3,email) in enumerate(AUTHORS):
        cell=table.getCellByName(('A','B')[idx%2]+str(idx//2+1));cell.String=''
        for prop in ('TopBorder','BottomBorder','LeftBorder','RightBorder'):setattr(cell,prop,line)
        cc=cell.createTextCursor();para(cell,cc,name,'Author','en',True)
        for value in (l1,l2,l3,email):para(cell,cc,value,'Affiliation','en',True)

def add_table(doc,cursor,node,lang):
    rows=node.find_all('tr'); data=[]
    for r in rows:
        data.append([re.sub(r'\s+',' ',c.get_text(' ',strip=True)) for c in r.find_all(['th','td'])])
    if not data:return
    cols=max(map(len,data)); table=doc.createInstance('com.sun.star.text.TextTable'); table.initialize(len(data),cols)
    table.IsWidthRelative=True;table.RelativeWidth=100;doc.Text.insertTextContent(cursor,table,False)
    for i,row in enumerate(data):
        for j in range(cols):
            cell=table.getCellByName(chr(65+j)+str(i+1));cell.String=row[j] if j<len(row) else ''
            cc=cell.createTextCursor();cc.gotoEnd(True);cc.ParaStyleName='table col head' if i==0 else 'table copy'
            if lang=='cn':cc.CharFontNameAsian='SimSun'
    doc.Text.insertControlCharacter(cursor,0,False)

def add_figure(doc,cursor,path,caption,lang):
    im=Image.open(path); ratio=im.height/im.width; width=8000; height=int(width*ratio)
    if height>7000: height=7000;width=int(height/ratio)
    cursor.ParaStyleName='Standard';cursor.ParaAdjust=3
    g=doc.createInstance('com.sun.star.text.TextGraphicObject');g.GraphicURL=uno.systemPathToFileUrl(str(path));g.Width=width;g.Height=height
    g.AnchorType=uno.Enum('com.sun.star.text.TextContentAnchorType','AS_CHARACTER')
    doc.Text.insertTextContent(cursor,g,False);doc.Text.insertControlCharacter(cursor,0,False)
    caption=re.sub(r'^(?:Fig\.|图)\s*\d+[\.　 ]*','',caption).strip()
    para(doc.Text,cursor,caption,'figure caption',lang,True);cursor.ParaStyleName='Standard';cursor.ParaAdjust=0

def build(lang,html_path,out_docx,out_pdf):
    ctx,desk=connect(); doc=desk.loadComponentFromURL(uno.systemPathToFileUrl(str(TEMPLATE)),'_blank',0,(pv('Hidden',True),))
    markup=naturalize(html_path.read_text(encoding='utf-8'),lang); soup=BeautifulSoup(markup,'html.parser')
    text=doc.Text;title=soup.find('h1').get_text(' ',strip=True)
    enum=text.createEnumeration()
    while enum.hasMoreElements():
        item=enum.nextElement()
        if item.supportsService('com.sun.star.text.Paragraph'):
            item.String=title;item.ParaStyleName='paper title'
            if lang=='cn':item.CharFontNameAsian='SimSun'
            break
    author_block(doc)
    main=doc.TextSections.getByName('区域2');main.Anchor.String=''
    current=text.createTextCursorByRange(main.Anchor.Start);current.gotoRange(main.Anchor.End,True)
    abstract=soup.select_one('.abstract').get_text(' ',strip=True);keywords=soup.select_one('.keywords').get_text(' ',strip=True)
    para(text,current,abstract,'Abstract',lang);para(text,current,keywords,'key words',lang)
    fig_index=0
    body=soup.body
    for node in body.children:
        if not isinstance(node,Tag) or node.name=='h1' or 'authors' in node.get('class',[]) or 'abstract' in node.get('class',[]) or 'keywords' in node.get('class',[]):continue
        if node.name=='h2':
            label=re.sub(r'^\d+\s*','',node.get_text(' ',strip=True)).strip();para(text,current,label.upper() if lang=='en' else label,'Heading 1',lang)
        elif node.name=='h3':
            label=re.sub(r'^\d+\.\d+\s*','',node.get_text(' ',strip=True)).strip();para(text,current,label,'Heading 2',lang)
        elif node.name=='p': para(text,current,node.get_text(' ',strip=True),'Text body',lang)
        elif node.name=='div' and 'formula' in node.get('class',[]): para(text,current,node.get_text(' ',strip=True),'equation',lang,True)
        elif node.name=='div' and 'algo' in node.get('class',[]): para(text,current,node.get_text(' ',strip=True),'Text body',lang)
        elif node.name=='table': add_table(doc,current,node,lang)
        elif node.name=='div' and 'figure' in node.get('class',[]):
            cap=node.select_one('.caption').get_text(' ',strip=True);add_figure(doc,current,OUT/'figures'/FIGS[fig_index],cap,lang);fig_index+=1
        elif node.name=='ol':
            for i,li in enumerate(node.find_all('li'),1):para(text,current,f'[{i}] {li.get_text(" ",strip=True)}','references',lang)
    props=(pv('FilterName','Office Open XML Text'),pv('Overwrite',True));doc.storeAsURL(uno.systemPathToFileUrl(str(out_docx)),props)
    doc.storeToURL(uno.systemPathToFileUrl(str(out_pdf)),(pv('FilterName','writer_pdf_Export'),pv('Overwrite',True)));doc.close(True)
    return markup

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'figures').exists():shutil.rmtree(OUT/'figures')
    shutil.copytree(SRC/'figures',OUT/'figures')
    en_html=SRC/'PHM_AntiForgetting_CrossCapacity_StatorFault_Latest_EN_v7_20260828.html';cn_html=SRC/'PHM跨容量定子故障抗遗忘迁移学习_最新中文版_v7_20260828.html'
    build('en',en_html,OUT/'PHM-Jinan2026_Huang_AntiForgettingTransfer_WORD_TEMPLATE_EN.docx',OUT/'PHM-Jinan2026_Huang_AntiForgettingTransfer_WORD_TEMPLATE_EN.pdf')
    build('cn',cn_html,OUT/'PHM-Jinan2026_Huang_AntiForgettingTransfer_WORD_TEMPLATE_CN.docx',OUT/'PHM-Jinan2026_Huang_AntiForgettingTransfer_WORD_TEMPLATE_CN.pdf')
    print(OUT)
if __name__=='__main__':main()
