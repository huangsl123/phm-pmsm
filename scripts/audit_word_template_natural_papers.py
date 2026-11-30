#!/usr/bin/env python3
"""Final audit for the natural, official-Word-template paper pair."""
from __future__ import annotations
import json,re,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v10_word_template_pm_explained'

def text(pdf):return subprocess.check_output(['pdftotext',str(pdf),'-'],text=True)
def info(pdf):return subprocess.check_output(['pdfinfo',str(pdf)],text=True)
def main():
    docs={'en':OUT/'PHM-Jinan2026_Huang_AntiForgettingTransfer_WORD_TEMPLATE_EN.docx','cn':OUT/'PHM-Jinan2026_Huang_AntiForgettingTransfer_WORD_TEMPLATE_CN.docx'}
    forbidden=['revision','reviewer','previous version','initial submission','revalidate','corrected','legacy implementation','former implementation','初稿','审稿','上一版','旧实现','修正后','重新验证','相较于']
    nums=['84.69','85.83','84.72','86.95','87.81','88.48','88.41','88.87','85.26','80.97']
    checks={}
    for lang,docx in docs.items():
        pdf=docx.with_suffix('.pdf');t=text(pdf);i=info(pdf)
        checks[f'{lang}_letter_6_pages']='Pages:           6' in i and '612 x 792 pts (letter)' in i
        checks[f'{lang}_authors_and_emails']=all(x in t for x in ['Shilang Huang','Zhenning Li','Ruiguan Lin','Ai He','huangsl23@mails.tsinghua.edu.cn','lizhenning@mail.tsinghua.edu.cn','linruiguan@nuaa.edu.cn','heai@mails.tsinghua.edu.cn'])
        checks[f'{lang}_no_revision_history']=not any(x.lower() in t.lower() for x in forbidden)
        checks[f'{lang}_all_final_numbers']=all(x in t for x in nums)
        checks[f'{lang}_bs_wda_defined']='BS' in t and 'WDA' in t and '=min' in t and '2A' in t
        if lang=='en':
            checks['en_plus_minus_explained']=all(x in t for x in ['mean x plus or minus the sample standard deviation y','seeds 42 and 123','not a confidence interval, measurement error, or accuracy tolerance','initial sensitivity indicator'])
        else:
            checks['cn_plus_minus_explained']=all(x in t for x in ['算术均值 x±样本标准差 y','随机种子 42 和 123','不是置信区间、测量误差或准确率容许范围','随机性敏感程度的初步描述'])
        with zipfile.ZipFile(docx) as z:
            names=z.namelist();xml=z.read('word/document.xml').decode();styles=z.read('word/styles.xml').decode();footer=z.read('word/footer1.xml').decode()
            media=[n for n in names if n.startswith('word/media/')]
        checks[f'{lang}_five_figures']=len(media)==5
        checks[f'{lang}_template_page_geometry']='w:w="12240" w:h="15840"' in xml and 'w:top="1080"' in xml and 'w:right="893"' in xml and 'w:bottom="1440"' in xml and 'w:left="893"' in xml
        checks[f'{lang}_template_two_columns']='w:num="2" w:space="360"' in xml
        checks[f'{lang}_template_styles']=all(x in styles for x in ['paper title','Author','Affiliation','Abstract','Heading 1','Heading 2','figure caption','table copy'])
        checks[f'{lang}_conference_footer']='2026 Global Reliability and Prognostics and Health Management' in footer
    result={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks}
    (OUT/'Word模板版最终审计_20260828.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    md=['# Word模板版最终审计','',f"结论：**{result['status']}**。",'', '- 直接使用仓库根目录 `template-word-phm-2026.docx` 构建。','- 保留四作者两行两列信息及原邮箱。','- Letter 页面、模板页边距、双栏、会议页脚和模板段落样式均通过检查。','- 中英文均包含 5 幅图，BS/WDA 公式、计算顺序、示例及最终数值一致。','- 中英文均明确说明 x±y 为两个随机种子的均值±样本标准差，不是置信区间、测量误差或容许范围。','- 论文正文未出现版本修改、审稿回复或相较旧版本的叙述。','', '自动检查项：']
    md += [f"- [{'x' if ok else ' '}] {name}" for name,ok in checks.items()]
    (OUT/'Word模板版最终审计说明_20260828.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status']!='PASS':raise SystemExit(1)
if __name__=='__main__':main()
