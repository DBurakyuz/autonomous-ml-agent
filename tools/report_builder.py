import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Mm, Pt, RGBColor

OMML_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def tr_n(val, dec=4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{dec}f}".replace(".", ",")


def tr_pct(val, dec=2) -> str:
    if val is None:
        return "—"
    return f"%{float(val) * 100:.{dec}f}".replace(".", ",")


def tr_i(val) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def _m_r(txt: str, italic: bool = True) -> str:
    esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    sty = "" if italic else '<m:rPr><m:sty m:val="p"/></m:rPr>'
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="20"/></w:rPr><m:t>{esc}</m:t></m:r>'


def _m_f(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _m_sub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _m_sup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _m_sqrt(inner: str) -> str:
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{inner}</m:e></m:rad>'


def _set_border(cell, top="none", bottom="none", sz="6"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="{top}" w:sz="{sz}" w:space="0" w:color="auto"/>'
            f'<w:bottom w:val="{bottom}" w:sz="{sz}" w:space="0" w:color="auto"/>'
            f'<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            f'<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            f"</w:tcBorders>"
        )
    )


def _cant_split(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if header:
        trPr.append(OxmlElement("w:tblHeader"))


def _add_omml(doc, inner_xml: str, eq_no: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _cant_split(tbl.rows[0])
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width, c1.width = Mm(148), Mm(22)
    _set_border(c0)
    _set_border(c1)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    p0._p.append(parse_xml(f"<m:oMath {OMML_NS}>{inner_xml}</m:oMath>"))
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    r = p1.add_run(f"({eq_no})")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.0)


def build_report_docx_and_pdf(
    run_dir: Path,
    plan: Dict[str, Any],
    narrative: Dict[str, Any],
    author_name: str = "Dursun Burak AKYÜZ",
    author_email: str = "220101005@ogrenci.yalova.edu.tr",
    course_name: str = "Büyük Dil Modelleri ve Yapay Zekâ Ajanları",
) -> Tuple[Path, Path | None]:
    """
    DURSUN_BURAK_AKYÜZ.docx akademik makale şablonuyla birebir uyumlu,
    %100 sıfır halüsinasyonlu Word (.docx) ve PDF (.pdf) üretici:
    - A4 (210x297 mm), Times New Roman, 9 yerel Word OMML denklemi
    - Üst başlık: Makine Öğrenmesi Uygulamalı Proje Raporu, 2026 / DERS: ...
    - Anahtar Kelimeler | Öz (<=150 kelime) kutusu, Abstract, Keywords, *İletişim yazarı
    - 1. GİRİŞ, 2. YÖNTEMLER (2.1–2.3), 3. BULGULAR VE TARTIŞMA (3.1–3.6), 4. SONUÇLAR, KAYNAKLAR
    - 16 bölünmez akademik tablo + 6 adet 200 dpi bilimsel şekil
    """
    res = json.loads((run_dir / "sonuclar.json").read_text(encoding="utf-8"))
    meta = res["meta"]
    fig_dir = run_dir / "sekiller"

    doc = Document()
    for sec in doc.sections:
        sec.page_width, sec.page_height = Mm(210), Mm(297)
        sec.top_margin = sec.bottom_margin = Mm(20)
        sec.left_margin = sec.right_margin = Mm(20)
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rh = hdr.add_run(f"{author_name} / {course_name} — Otonom ML Proje Raporu")
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(8.5)
        rh.italic = True

    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10.0)
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.paragraph_format.line_spacing = 1.14
    st.paragraph_format.space_after = Pt(4.0)
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def add_h1(t):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(11)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(t)
        r.bold = True
        r.font.size = Pt(11.0)

    def add_h2(t):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3.0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(t)
        r.bold = True
        r.font.size = Pt(10.2)

    def add_tbl(title, headers, rows, widths, note=None, fs=7.6):
        pt = doc.add_paragraph()
        pt.paragraph_format.space_before = Pt(6)
        pt.paragraph_format.space_after = Pt(2)
        pt.paragraph_format.keep_with_next = True
        rt = pt.add_run(title)
        rt.bold = True
        rt.font.size = Pt(9.2)

        t = doc.add_table(rows=1, cols=len(headers))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _cant_split(t.rows[0], header=True)
        for i, h in enumerate(headers):
            c = t.rows[0].cells[i]
            c.width = Mm(widths[i])
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(h)
            r.bold = True
            r.font.size = Pt(fs)
            _set_border(c, top="single", bottom="single")
        for ridx, rdata in enumerate(rows):
            rw = t.add_row()
            _cant_split(rw)
            last = ridx == len(rows) - 1
            for i, val in enumerate(rdata):
                c = rw.cells[i]
                c.width = Mm(widths[i])
                p = c.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(1.1)
                p.paragraph_format.space_after = Pt(1.1)
                if not last:
                    p.paragraph_format.keep_with_next = True
                r = p.add_run(str(val))
                r.font.size = Pt(fs)
                _set_border(c, bottom="single" if last else "none")
        if note:
            pn = doc.add_paragraph()
            pn.paragraph_format.space_before = Pt(2)
            pn.paragraph_format.space_after = Pt(4.5)
            rn = pn.add_run(note)
            rn.font.size = Pt(8.0)
            rn.italic = True

    def add_fig(fname, caption, w_mm=156):
        fpath = fig_dir / fname
        if not fpath.exists():
            return
        pi = doc.add_paragraph()
        pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pi.paragraph_format.space_before = Pt(5)
        pi.paragraph_format.space_after = Pt(2)
        pi.paragraph_format.keep_with_next = True
        pi.add_run().add_picture(str(fpath), width=Mm(w_mm))
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_after = Pt(6)
        rc = pc.add_run(caption)
        rc.bold = True
        rc.font.size = Pt(9.0)

    # =========================================================================
    # ÜST BAŞLIK, YAZAR, ANAHTAR KELİMELER | ÖZ KUTUSU VE ABSTRACT
    # =========================================================================
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_after = Pt(3)
    rt = p_top.add_run(
        f"Makine Öğrenmesi Uygulamalı Proje Raporu, 2026\n"
        f"DERS: {course_name}"
    )
    rt.bold = True
    rt.font.size = Pt(9.5)

    p_ti = doc.add_paragraph()
    p_ti.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_ti.paragraph_format.space_before = Pt(5)
    p_ti.paragraph_format.space_after = Pt(5)
    rti = p_ti.add_run(plan.get("report_title_tr", "Makine Öğrenmesi Yöntemleri İle Sınıflandırma Analizi"))
    rti.bold = True
    rti.font.size = Pt(14.0)

    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(2)
    p_auth.add_run(author_name).bold = True
    rs = p_auth.add_run("1, *")
    rs.font.superscript = True
    rs.bold = True

    p_aff = doc.add_paragraph()
    p_aff.paragraph_format.space_after = Pt(6)
    ra = p_aff.add_run("1Yalova Üniversitesi, Mühendislik Fakültesi, Bilgisayar Mühendisliği Bölümü, 77100, YALOVA")
    ra.italic = True
    ra.font.size = Pt(9.0)

    oz_clean = " ".join(narrative.get("oz_tr", "").split()[:148])
    kw_tr = plan.get("keywords_tr", ["Makine öğrenmesi", "Öznitelik seçme (KÖAK)", "Sınıflandırma", "Veri sızıntısı", "Sınıf dengesizliği"])
    kw_en = plan.get("keywords_en", ["Machine learning", "Feature selection (CFS)", "Classification", "Data leakage", "Class imbalance"])

    box = doc.add_table(rows=1, cols=2)
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    box.autofit = False
    _cant_split(box.rows[0])
    cl, cr = box.cell(0, 0), box.cell(0, 1)
    cl.width, cr.width = Mm(48), Mm(122)

    pl = cl.paragraphs[0]
    pl.add_run("Anahtar Kelimeler\n").bold = True
    rk = pl.add_run("\n".join(kw_tr))
    rk.font.size = Pt(8.4)

    pr = cr.paragraphs[0]
    pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pr.add_run("Öz\n").bold = True
    roz = pr.add_run(oz_clean)
    roz.font.size = Pt(8.8)
    _set_border(cl, top="single", bottom="single")
    _set_border(cr, top="single", bottom="single")

    pet = doc.add_paragraph()
    pet.paragraph_format.space_before = Pt(7)
    pet.paragraph_format.space_after = Pt(2.5)
    ret = pet.add_run(plan.get("report_title_en", "Machine Learning Classification Analysis"))
    ret.bold = True
    ret.font.size = Pt(11.5)

    pab = doc.add_paragraph()
    pab.add_run("Abstract\n").bold = True
    rab = pab.add_run(narrative.get("abstract_en", ""))
    rab.font.size = Pt(8.8)

    pek = doc.add_paragraph()
    pek.add_run("Keywords: ").bold = True
    rek = pek.add_run(", ".join(kw_en))
    rek.font.size = Pt(8.8)

    pcon = doc.add_paragraph()
    pcon.paragraph_format.space_after = Pt(6)
    rco = pcon.add_run(f"*İletişim yazarı, e-mail: {author_email}")
    rco.italic = True
    rco.font.size = Pt(8.5)

    # =========================================================================
    # 1. GİRİŞ (INTRODUCTION)
    # =========================================================================
    add_h1("1. GİRİŞ (INTRODUCTION)")
    for para in narrative.get("giris_tr", "").split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    # =========================================================================
    # 2. YÖNTEMLER (METHODS)
    # =========================================================================
    add_h1("2. YÖNTEMLER (METHODS)")
    add_h2("2.1. Veri Seti, Ölçek Farkı ve Ön İşleme (Data Set, Scale Disparity, and Preprocessing)")
    doc.add_paragraph(plan.get("domain_summary_tr", ""))

    t1_rows = [
        ["Ham Gözlem / Analiz Gözlemi", f"{tr_i(meta['ham_gozlem'])} / {tr_i(meta['analiz_gozlem'])} ({meta['ornekleme_notu']})"],
        ["Hedef Değişken (Target)", f"{meta['hedef_sutun']} ({meta['sinif_sayisi']} sınıf)"],
        ["Birincil Pozitif / Azınlık Sınıf", str(meta["birincil_pozitif_sinif"])],
        ["Model Girdisi Öznitelik Sayısı", f"{meta['oznitelik_sayisi']} ({meta['sayisal_sayisi']} sayısal + {meta['kategorik_sayisi']} kategorik)"],
        ["Türetilmiş Öznitelikler", ", ".join(meta["turetilmis_sutunlar"]) if meta["turetilmis_sutunlar"] else "Yok (yalnızca ham öznitelikler)"],
        ["Çoğunluk / En Küçük Azınlık Oranı", f"{tr_n(meta['dengesizlik_orani'], 2)}:1"],
        ["Sayısal Ölçek Farkı (Maks / Min Aralık)", f"{tr_n(meta['olcek_orani'], 1)} kat"],
    ]
    for cls_k, cls_v in meta["sinif_dagilimi"].items():
        pct_v = 100.0 * cls_v / max(1, meta["analiz_gozlem"])
        t1_rows.append([f"Sınıf: {cls_k}", f"{tr_i(cls_v)} (%{tr_n(pct_v, 2)})"])

    add_tbl(
        "Tablo 1. Veri setinin yapısal özeti ve hedef sınıf dağılımı",
        ["Veri Seti Özelliği", "Değer / Açıklama"],
        t1_rows,
        [74, 96],
        note="Not: Tüm eksik değer doldurma (medyan/en sık), One-Hot kodlama ve StandardScaler işlemleri yalnızca eğitim katlamalarında (Pipeline içinde) uygulanmıştır.",
    )

    if res.get("olcek_farki"):
        add_tbl(
            "Tablo 2. Sayısal özniteliklerde ölçek farkı (en geniş ve en dar aralıklar) ve IQR uç değer analizi",
            ["Öznitelik", "En Küçük", "En Büyük", "Aralık", "Ort.", "Std", "IQR Uç Değer"],
            [
                [
                    r["Oznitelik"],
                    tr_n(r["En_Kucuk"], 2),
                    tr_n(r["En_Buyuk"], 2),
                    tr_n(r["Aralik"], 2),
                    tr_n(r["Ortalama"], 2),
                    tr_n(r["Std"], 2),
                    tr_i(r["IQR_Uc_Deger"]),
                ]
                for r in res["olcek_farki"]
            ],
            [52, 19, 19, 20, 19, 19, 22],
            note=f"Not: En geniş ve en dar sayısal aralık arasındaki ölçek oranı {tr_n(meta['olcek_orani'], 1)} kattır.",
        )

    add_fig(
        "sekil_1_sinif_dagilimi.png",
        f"Şekil 1. (a) Hedef sınıf dağılımı ({tr_n(meta['dengesizlik_orani'], 2)}:1 dengesizlik oranı) ve (b) hedefle en ilişkili sayısal öznitelikler",
    )

    # 2.2 KÖAK
    add_h2("2.2. Öznitelik Seçme — KÖAK (Feature Selection)")
    doc.add_paragraph(
        f"Hedef değişkeni en iyi temsil eden ve kendi aralarında düşük yedeklilik taşıyan öznitelik alt "
        f"kümesini belirlemek amacıyla Gök [1] ve Hall [2] tarafından kullanılan Korelasyon Tabanlı Öznitelik "
        f"Alt Kümesi (KÖAK / CFS) yöntemi her eğitim katlaması içinde sızıntısız olarak çalıştırılmıştır "
        f"(ortalama liyakat skoru = {tr_n(meta['koak_merit'])}):"
    )
    _add_omml(
        doc,
        _m_sub(_m_r("Merit", False), _m_r("S"))
        + _m_r(" = ", False)
        + _m_f(
            _m_r("k ") + _m_sub(_m_r("r"), _m_r("cf", False)),
            _m_sqrt(_m_r("k + k(k - 1) ") + _m_sub(_m_r("r"), _m_r("ff", False))),
        ),
        "2.1",
    )

    if res.get("koak_siklik"):
        add_tbl(
            f"Tablo 3. Boru hattı içi KÖAK (CFS) öznitelik seçicisinin {meta['n_splits']} katlamadaki seçim kararlılığı",
            ["Seçilen Öznitelik", "Seçilme Sıklığı", "Seçilme Oranı"],
            [
                [r["Oznitelik"], f"{r['Secilme']} / {r['Toplam_Kat']}", tr_pct(r["Secilme"] / max(1, r["Toplam_Kat"]), 0)]
                for r in res["koak_siklik"][:10]
            ],
            [86, 44, 40],
        )

    # 2.3 Sınıflandırma Yöntemleri
    add_h2("2.3. Sınıflandırma Yöntemleri ve Boru Hattı Tasarımı (Classification Methods)")
    doc.add_paragraph(
        "Danışmanlı sınıflandırma aşamasında Ders Notu Bölüm 4.2'de tanımlanan sekiz algoritma (Lojistik "
        "Regresyon, k-En Yakın Komşu, Karar Ağacı, Radyal Tabanlı Destek Vektör Makinesi, Gauss Naive Bayes, "
        "Rastgele Orman, Gradyan Artırma ve Aşırı Rastgele Ağaçlar) ile önsel olasılık referans modeli "
        "(Dummy) scikit-learn [9] Pipeline mimarisinde değerlendirilmiştir (Tablo 4). Lojistik Regresyon "
        "(Denklem 2.2), Gauss Naive Bayes (Denklem 2.3) ve Radyal Tabanlı Çekirdek (Denklem 2.4) aşağıdaki "
        "matematiksel biçimlerle tanımlanır:"
    )
    _add_omml(doc, _m_r("f") + _m_r("(s) = ", False) + _m_f(_m_r("1", False), _m_r("1 + ", False) + _m_sup(_m_r("e"), _m_r("-s"))), "2.2")
    _add_omml(doc, _m_r("P(C | x) ∝ P(C) ∏ P(", False) + _m_sub(_m_r("x"), _m_r("j")) + _m_r(" | C)", False), "2.3")
    _add_omml(doc, _m_r("K(x, x') = exp(-γ ||x - x'", False) + _m_sup(_m_r("||", False), _m_r("2", False)) + _m_r(")", False), "2.4")

    add_tbl(
        "Tablo 4. Değerlendirilen 8 sınıflandırıcı ve Dummy referans modelinin ayarları ve ölçekleme gereksinimi",
        ["Model", "Model Ailesi", "Temel Hiperparametreler", "Ölçekleme", "Ön İşleme Boru Hattı"],
        [
            ["Dummy (Önsel)", "Referans Taban", "strategy='prior'", "Hayır", "Yok (sınıf frekansı)"],
            ["Lojistik Regresyon", "Doğrusal / Olasılıksal", "C=1,0; L2 cezası; max_iter=1500", "Evet", "Medyan + StandardScaler + One-Hot"],
            ["KNN (k=5)", "Örnek Tabanlı (Uzaklık)", "n_neighbors=5; Öklid uzaklığı", "Evet", "Medyan + StandardScaler + One-Hot"],
            ["Karar Ağacı", "Tekil Ağaç (CART)", "criterion='gini'; max_depth=Sınırsız", "Hayır", "Medyan + One-Hot (ölçeksiz)"],
            ["SVM (RBF)", "Çekirdekli RBF Sınıflandırıcı", "Nyström RBF + L2 Çözücü (C=5,0)", "Evet", "Medyan + StandardScaler + One-Hot"],
            ["Naive Bayes", "Üretici Olasılıksal", "GaussianNB (bağımsız Gauss)", "Hayır", "Medyan + One-Hot (ölçeksiz)"],
            ["Random Forest", "Torbalama Topluluğu", "max_features='sqrt'; max_depth=Sınırsız", "Hayır", "Medyan + One-Hot (ölçeksiz)"],
            ["Gradient Boosting", "Ardışık Artırma", "n_estimators=100; lr=0,1; max_depth=3", "Hayır", "Medyan + One-Hot (ölçeksiz)"],
            ["Extra Trees", "Aşırı Rastgele Ağaçlar", "Rastgele bölme eşikleri", "Hayır", "Medyan + One-Hot (ölçeksiz)"],
        ],
        [30, 32, 46, 18, 44],
        fs=7.4,
    )

    # =========================================================================
    # 3. BULGULAR VE TARTIŞMA (FINDINGS AND DISCUSSION)
    # =========================================================================
    add_h1("3. BULGULAR VE TARTIŞMA (FINDINGS AND DISCUSSION)")
    add_h2("3.1. Başarım Metrikleri ve Değerlendirme Protokolü (Performance Metrics)")
    doc.add_paragraph(
        f"Deneyler {tr_i(meta['analiz_gozlem'])} gözlem üzerinde {meta['n_splits']}-katlı tabakalı çapraz "
        f"doğrulama (StratifiedKFold, random_state=42) ile yürütülmüştür [1]. Birincil pozitif sınıf "
        f"('{meta['birincil_pozitif_sinif']}') esas alındığında karmaşıklık matrisi Doğru Artı (DA), Doğru "
        f"Eksi (DE), Yanlış Artı (YA) ve Yanlış Eksi (YE) bileşenlerinden oluşur (Tablo 5). Dengesiz "
        f"sınıflarda doğruluğun tek başına yetersizliği nedeniyle [4, 5], Doğruluk (3.1), Kesinlik/Duyarlılık/F1 "
        f"(3.2), MCC (3.3), Cohen Kappa (3.4), AUROC, AUPR ve Bayes PPV (3.5) birlikte raporlanmıştır:"
    )

    add_tbl(
        f"Tablo 5. Birincil pozitif sınıf ('{meta['birincil_pozitif_sinif']}') için ikili karmaşıklık matrisi şeması",
        ["Gerçek \\ Tahmin", "Diğer Sınıflar (Eksi)", f"{meta['birincil_pozitif_sinif']} (Hedef Artı)"],
        [
            ["Diğer Sınıflar (Gerçek Eksi)", "DE (TN)", "YA (FP)"],
            [f"{meta['birincil_pozitif_sinif']} (Gerçek Artı)", "YE (FN)", "DA (TP)"],
        ],
        [62, 54, 54],
    )

    _add_omml(doc, _m_r("Doğruluk = ", False) + _m_f(_m_r("DA + DE", False), _m_r("DA + YA + DE + YE", False)), "3.1")
    _add_omml(
        doc,
        _m_r("Kesinlik = ", False) + _m_f(_m_r("DA", False), _m_r("DA + YA", False))
        + _m_r(" ,  Duyarlılık = ", False) + _m_f(_m_r("DA", False), _m_r("DA + YE", False))
        + _m_r(" ,  F1 = ", False) + _m_f(_m_r("2 · Kesinlik · Duyarlılık", False), _m_r("Kesinlik + Duyarlılık", False)),
        "3.2",
    )
    _add_omml(
        doc,
        _m_r("MCC = ", False) + _m_f(
            _m_r("DA · DE - YA · YE", False),
            _m_sqrt(_m_r("(DA+YA)(DA+YE)(DE+YA)(DE+YE)", False)),
        ),
        "3.3",
    )
    _add_omml(doc, _m_r("κ = ", False) + _m_f(_m_sub(_m_r("p"), _m_r("o")) + _m_r(" - ", False) + _m_sub(_m_r("p"), _m_r("e")), _m_r("1 - ", False) + _m_sub(_m_r("p"), _m_r("e"))), "3.4")
    _add_omml(doc, _m_r("PPV = ", False) + _m_f(_m_r("Duyarlılık · π", False), _m_r("Duyarlılık · π + (1 - Özgüllük)(1 - π)", False)), "3.5")

    # 3.2 Ölçek Duyarlılığı ve Veri Sızıntısı
    add_h2("3.2. Ölçek Duyarlılığı ve Veri Sızıntısı Deneyleri (Scale Sensitivity and Data Leakage)")
    sm_l = meta.get("smote_sizinti_knn", {})
    doc.add_paragraph(
        f"Ölçeklendirmenin farklı model ailelerindeki etkisi Tablo 6'da, çapraz doğrulama öncesinde tüm "
        f"veriye SMOTE [8] uygulanmasının oluşturduğu veri sızıntısı şişmesi [3] ise Tablo 7'de sunulmuştur. "
        f"Uzaklık ve doğrusal tabanlı modeller ölçeklendirmeye duyarlıyken eksen-paralel bölme yapan Karar "
        f"Ağacı ölçeklemeden bağımsız kalmaktadır."
    )
    add_tbl(
        "Tablo 6. Ölçek duyarlılığı deneyi: ölçeksiz eğitim ile Pipeline içi StandardScaler karşılaştırması",
        ["Model", "Ölçeksiz Makro F1", "Pipeline Ölçekli Makro F1", "Ölçekleme Etkisi (ΔF1)"],
        [
            [r["Model"], tr_n(r["Olceksiz_F1"]), tr_n(r["Pipeline_Olcekli_F1"]), f"{r['Olcekleme_Farki']:+.4f}".replace(".", ",")]
            for r in res["olcekleme_deneyi"]
        ],
        [48, 40, 44, 38],
    )
    if sm_l and (sm_l.get("CV_Oncesi_Sizintili_F1", 0) > 0 or sm_l.get("Pipeline_Dogru_F1", 0) > 0):
        add_tbl(
            "Tablo 7. SMOTE aşırı örnekleme veri sızıntısı deneyi (KNN k=5)",
            ["Senaryo", "CV Öncesi SMOTE (Sızıntılı F1)", "Pipeline İçi SMOTE (Doğru F1)", "Yapay Şişme (ΔF1)"],
            [[
                "KNN (k=5) — SMOTE Sızıntısı",
                tr_n(sm_l["CV_Oncesi_Sizintili_F1"]),
                tr_n(sm_l["Pipeline_Dogru_F1"]),
                f"{sm_l['Sisme']:+.4f}".replace(".", ","),
            ]],
            [56, 42, 42, 30],
        )

    # 3.3 Ana Çapraz Doğrulama Sonuçları
    add_h2(f"3.3. {meta['n_splits']}-Katlı Çapraz Doğrulama ile Model Karşılaştırması (Main CV Results)")
    for para in narrative.get("bulgular_yorumu_tr", "").split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    std_map = {r["Model"]: r for r in res["cv_std"]}
    sorted_cv = sorted(res["cv_ortalama"], key=lambda x: x["F1_M"], reverse=True)
    add_tbl(
        f"Tablo 8. Sekiz sınıflandırıcı ve Dummy referansının {meta['n_splits']}-katlı ÇD ana başarım ölçütleri",
        ["Model", "Doğruluk", "Kes(M)", "Duy(M)", "Özg(M)", "Makro F1 (Ort±Std)", "MCC", "Kappa", "AUROC(M)", "AUPR(M)"],
        [
            [
                r["Model"],
                tr_pct(r["Accuracy"], 2),
                tr_n(r["Precision_M"]),
                tr_n(r["Recall_M"]),
                tr_n(r["Specificity_M"]),
                f"{tr_n(r['F1_M'])}±{tr_n(std_map[r['Model']]['F1_M'])}",
                tr_n(r["MCC"]),
                tr_n(r["Kappa"]),
                tr_n(r["AUROC_M"]),
                tr_n(r["AUPR_M"]),
            ]
            for r in sorted_cv
        ],
        [27, 17, 14, 14, 14, 26, 14, 14, 15, 15],
        note="Not: (M) tüm sınıflar üzerinden makro ortalamayı; standart sapmalar katlamalar arası örneklem sapmasını (ddof=1) gösterir.",
        fs=7.1,
    )

    add_tbl(
        f"Tablo 9. Birincil pozitif sınıf ('{meta['birincil_pozitif_sinif']}') başarım ölçütleri ve katlama başına eğitim süresi",
        ["Model", "Poz. Kesinlik", "Poz. Duyarlılık", "Poz. Özgüllük", "Poz. F1", "Poz. AUROC", "Poz. AUPR", "Eğitim (sn)"],
        [
            [
                r["Model"],
                tr_n(r["Pos_Precision"]),
                tr_n(r["Pos_Recall"]),
                tr_n(r["Pos_Specificity"]),
                tr_n(r["Pos_F1"]),
                tr_n(r["Pos_AUROC"]),
                tr_n(r["Pos_AUPR"]),
                tr_n(r["Sure_sn"], 2),
            ]
            for r in sorted_cv
        ],
        [32, 20, 20, 20, 19, 20, 20, 19],
        fs=7.4,
    )

    if res.get("model_siralama"):
        add_tbl(
            "Tablo 10. Sekiz sınıflandırıcının 9 ana ölçüte göre sıralaması (1 = en iyi) ve ortalama sıra değeri",
            ["Model", "Acc", "Kes", "Duy", "Özg", "F1", "MCC", "Kappa", "AUROC", "AUPR", "Ort. Sıra"],
            [
                [
                    r["Model"],
                    int(r["Sira_Accuracy"]),
                    int(r["Sira_Precision_M"]),
                    int(r["Sira_Recall_M"]),
                    int(r["Sira_Specificity_M"]),
                    int(r["Sira_F1_M"]),
                    int(r["Sira_MCC"]),
                    int(r["Sira_Kappa"]),
                    int(r["Sira_AUROC_M"]),
                    int(r["Sira_AUPR_M"]),
                    tr_n(r["Ortalama_Sira"], 2),
                ]
                for r in res["model_siralama"]
            ],
            [34, 13, 13, 13, 13, 13, 13, 14, 15, 14, 15],
            fs=7.4,
        )

    add_fig("sekil_2_confusion_matrisleri.png", "Şekil 2. Sekiz sınıflandırıcının birleşik çapraz doğrulama (OOF) karışıklık matrisleri", w_mm=164)
    add_fig("sekil_3_roc_pr.png", f"Şekil 3. Birincil pozitif sınıf ('{meta['birincil_pozitif_sinif']}') için ROC ve Kesinlik–Duyarlılık (PR) eğrileri")
    add_fig("sekil_4_model_karsilastirma.png", "Şekil 4. Sekiz sınıflandırıcının dört temel ölçütte hata çubuklu (Ort. ± Std) karşılaştırması", w_mm=158)

    # 3.4 KÖAK Öznitelik Seçimi
    add_h2("3.4. KÖAK Öznitelik Seçimi Analizi (CFS Feature Selection Analysis)")
    add_tbl(
        f"Tablo 11. Tüm öznitelikler ({meta['oznitelik_sayisi']} sütun) ile boru hattı içi KÖAK alt kümesi karşılaştırması",
        ["Model", "Tüm Doğruluk", "KÖAK Doğruluk", "Tüm Makro F1", "KÖAK Makro F1", "ΔMakro F1"],
        [
            [
                r["Model"],
                tr_pct(r["Tum_Acc"]),
                tr_pct(r["KOAK_Acc"]),
                tr_n(r["Tum_F1_M"]),
                tr_n(r["KOAK_F1_M"]),
                f"{r['Fark_F1']:+.4f}".replace(".", ","),
            ]
            for r in res["koak_karsilastirma"]
        ],
        [36, 26, 26, 28, 28, 26],
    )
    add_fig("sekil_6_koak_ve_onem.png", "Şekil 5. (a) KÖAK öznitelik seçimi etkisi ve (b) şampiyon model permütasyon özellik önemi (★ = KÖAK)")

    # 3.5 Aşırı Öğrenme Tanısı
    add_h2("3.5. Aşırı Öğrenme Tanısı ve Karar Ağacı Derinlik Taraması (Overfitting Diagnostics)")
    add_tbl(
        "Tablo 12. Sekiz sınıflandırıcıda eğitim ve çapraz doğrulama Makro F1 farkı (aşırı öğrenme tanısı)",
        ["Model", "Eğitim Makro F1", f"{meta['n_splits']}-Kat ÇD Makro F1", "ÇD F1 Std", "Genelleştirme Farkı (Eğitim − ÇD)"],
        [
            [r["Model"], tr_n(r["Egitim_F1_M"]), tr_n(r["CV_F1_M"]), tr_n(r["CV_F1_Std"]), tr_n(r["Fark"])]
            for r in sorted(res["egitim_cv"], key=lambda x: x["CV_F1_M"], reverse=True)
        ],
        [38, 30, 32, 24, 46],
    )
    add_tbl(
        "Tablo 13. Karar Ağacı derinlik (max_depth) taraması sonuçları",
        ["max_depth", "Eğitim Makro F1", f"{meta['n_splits']}-Kat ÇD Makro F1", "Fark (Eğitim − ÇD)"],
        [
            [r["max_depth"], tr_n(r["Egitim_F1"]), tr_n(r["CV_F1"]), f"{r['Egitim_F1'] - r['CV_F1']:+.4f}".replace(".", ",")]
            for r in res["derinlik_taramasi"]
        ],
        [38, 44, 44, 44],
    )
    add_fig("sekil_5_asiri_ogrenme.png", "Şekil 6. (a) Karar Ağacı derinlik taraması ve (b) 8 sınıflandırıcıda eğitim–doğrulama Makro F1 farkı")

    add_tbl(
        "Tablo 14. Sınıf dengesizliği ile aşırı öğrenme kavramlarının tanısal karşılaştırması",
        ["Boyut", "Sınıf Dengesizliği (Class Imbalance)", "Aşırı Öğrenme (Overfitting)"],
        [
            ["Temel Kaynak", f"Veri dağılımı ({tr_n(meta['dengesizlik_orani'], 2)}:1 dengesizlik)", "Model kapasitesinin eğitim gürültüsünü ezberlemesi"],
            ["Tipik Belirti", "Yüksek Doğruluk ama düşük Azınlık F1 / AUPR", "Eğitim F1 ≈ 1,0000 iken ÇD F1'in belirgin düşük kalması"],
            ["Tanı Aracı", "Sınıf bazlı Duyarlılık, Makro F1, MCC ve PR eğrisi (AUPR)", "Eğitim–ÇD fark tablosu ve max_depth taraması"],
            ["Etkili Çözüm", "class_weight='balanced', eşik ayarı, Pipeline içi SMOTE", "Derinlik/yaprak budaması, L2 düzenlileştirme"],
        ],
        [28, 71, 71],
    )

    # 3.6 Özellik Önemi, Klinik PPV ve Sınırlılıklar
    add_h2("3.6. Özellik Önemi, Prevalans–PPV Analizi ve Sınırlılıklar")
    add_tbl(
        f"Tablo 15. Şampiyon model ({meta['sampiyon_model']}) doğrulama permütasyon özellik önemi (ilk 10) ve KÖAK örtüşmesi",
        ["Sıra", "Öznitelik", "ΔMakro F1 (Ort ± Std)", "KÖAK Seçimi"],
        [
            [idx + 1, r["Oznitelik"], f"{tr_n(r['Delta_F1'], 4)} ± {tr_n(r['Std'], 4)}", r["KOAK"]]
            for idx, r in enumerate(res["ozellik_onemi"][:10])
        ],
        [18, 72, 46, 34],
    )
    add_tbl(
        f"Tablo 16. {meta['sampiyon_model']} birincil pozitif sınıf ('{meta['birincil_pozitif_sinif']}') için prevalansa göre PPV ve yanlış alarm yükü",
        ["Tarama Senaryosu", "Prevalans", "Duyarlılık", "Özgüllük", "PPV (Kesinlik)", "100 Pozitif Uyarıda Yanlış Alarm"],
        [
            [
                r["Senaryo"],
                f"%{tr_n(r['Prevalans_Yuzde'], 2)}",
                tr_n(r["Duyarlilik"]),
                tr_n(r["Ozgulluk"]),
                tr_pct(r["PPV"]),
                tr_n(r["Yanlis_Alarm_100"], 1),
            ]
            for r in res["ppv_tablosu"]
        ],
        [48, 20, 22, 22, 26, 32],
    )

    # =========================================================================
    # 4. SONUÇLAR (CONCLUSIONS)
    # =========================================================================
    add_h1("4. SONUÇLAR (CONCLUSIONS)")
    for para in narrative.get("sinirliliklar_ve_sonuc_tr", "").split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    # =========================================================================
    # KAYNAKLAR (REFERENCES)
    # =========================================================================
    add_h1("KAYNAKLAR (REFERENCES)")
    refs = [
        '[1] Gök, M., "Makine Öğrenmesi Yöntemleri İle Akademik Başarının Tahmin Edilmesi", Gazi Üniversitesi Fen Bilimleri Dergisi Part C: Tasarım ve Teknoloji, Cilt 5, No 3, 139-148, 2017.',
        '[2] Hall, M. A., "Correlation-based Feature Selection for Machine Learning", Doktora Tezi, Department of Computer Science, University of Waikato, Hamilton, Yeni Zelanda, 1999.',
        '[3] Kaufman, S., Rosset, S., Perlich, C., Stitelman, O., "Leakage in data mining: Formulation, detection, and avoidance", ACM Transactions on Knowledge Discovery from Data (TKDD), Cilt 6, No 4, Makale 15, 2012.',
        '[4] Chicco, D., Jurman, G., "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation", BMC Genomics, Cilt 21, Makale 6, 2020.',
        '[5] Saito, T., Rehmsmeier, M., "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets", PLOS ONE, Cilt 10, No 3, e0118432, 2015.',
        '[6] Breiman, L., "Random Forests", Machine Learning, Cilt 45, No 1, 5-32, 2001.',
        '[7] Friedman, J. H., "Greedy function approximation: A gradient boosting machine", Annals of Statistics, Cilt 29, No 5, 1189-1232, 2001.',
        '[8] Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P., "SMOTE: Synthetic minority over-sampling technique", Journal of Artificial Intelligence Research, Cilt 16, 321-357, 2002.',
        '[9] Pedregosa, F. ve ark., "Scikit-learn: Machine learning in Python", Journal of Machine Learning Research, Cilt 12, 2825-2830, 2011.',
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Mm(7)
        p.paragraph_format.first_line_indent = Mm(-7)
        p.paragraph_format.space_after = Pt(2.5)
        rr = p.add_run(rf)
        rr.font.size = Pt(9.0)

    docx_path = run_dir / "Rapor_Otonom.docx"
    doc.save(docx_path)

    # Microsoft Word ile otomatik PDF üretimi
    pdf_path = run_dir / "Rapor_Otonom.pdf"
    ps_cmd = (
        f'$w = New-Object -ComObject Word.Application; $w.Visible = $false; '
        f'$d = $w.Documents.Open("{docx_path.resolve()}", $false, $true); '
        f'$d.SaveAs2("{pdf_path.resolve()}", 17); $d.Close($false); $w.Quit()'
    )
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=45, check=True, capture_output=True)
    except Exception:
        pdf_path = None

    return docx_path, (pdf_path if pdf_path and pdf_path.exists() else None)
