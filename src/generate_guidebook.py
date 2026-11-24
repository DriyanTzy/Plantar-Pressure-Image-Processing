import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

# =============================================================================
# Custom Numbered Canvas for Dynamic "Halaman X dari Y" and Running Header/Footer
# =============================================================================
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages):
        # Don't draw header/footer on cover page (Page 1)
        if self._pageNumber == 1:
            return

        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))

        # Running Header
        header_text = "PANDUAN PRESENTASI & SIDANG: SISTEM ANALISIS CITRA TELAPAK KAKI"
        self.drawString(40, 810, header_text)
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(40, 804, 555, 804)

        # Running Footer
        page_str = f"Halaman {self._pageNumber} dari {total_pages}"
        self.drawRightString(555, 25, page_str)
        footer_text = "Metodologi Pengolahan Citra Digital • Cavanagh Arch Index • Triase Hybrid 5-Fold"
        self.drawString(40, 25, footer_text)
        self.line(40, 35, 555, 35)

        self.restoreState()


def build_guidebook_pdf(output_pdf_path):
    # Setup document: A4 (595.27 x 841.89 pt) with 40 pt margins
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=48,
        bottomMargin=48
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette
    PRIMARY = colors.HexColor("#1A365D")   # Deep Navy
    SECONDARY = colors.HexColor("#2B6CB0") # Slate Blue
    ACCENT = colors.HexColor("#2C7A7B")    # Teal/Dark Cyan
    TEXT_DARK = colors.HexColor("#2D3748") # Charcoal
    BG_LIGHT = colors.HexColor("#F7FAFC")  # Off-White
    BORDER_COLOR = colors.HexColor("#E2E8F0")

    # Typography Styles
    title_style = ParagraphStyle(
        'CoverTitle',
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=30,
        textColor=PRIMARY,
        alignment=1, # Center
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=SECONDARY,
        alignment=1,
        spaceAfter=20
    )

    h1_style = ParagraphStyle(
        'H1',
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=19,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'H2',
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=SECONDARY,
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyDark',
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=TEXT_DARK,
        alignment=4, # Justified
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'BulletText',
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=TEXT_DARK,
        leftIndent=14,
        spaceAfter=4
    )

    code_style = ParagraphStyle(
        'CodeText',
        fontName='Courier',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1A202C")
    )

    callout_style = ParagraphStyle(
        'CalloutText',
        fontName='Helvetica-Oblique',
        fontSize=9,
        leading=13,
        textColor=PRIMARY
    )

    story = []

    # =========================================================================
    # HALAMAN 1: COVER PAGE EKSEKUTIF
    # =========================================================================
    story.append(Spacer(1, 40))
    # Badge Kategori
    badge_data = [[Paragraph("<font color='#2B6CB0'><b>BUKU PANDUAN RESMI PRESENTASI & SIDANG TUGAS AKHIR</b></font>", ParagraphStyle('B', fontName='Helvetica-Bold', fontSize=10, alignment=1))]]
    badge_table = Table(badge_data, colWidths=[515])
    badge_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#BEE3F8")),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ]))
    story.append(badge_table)
    story.append(Spacer(1, 25))

    story.append(Paragraph("SISTEM DETEKSI DINI KELAINAN STRUKTUR TELAPAK KAKI", title_style))
    story.append(Paragraph("Analisis Citra Tekanan Plantar Menggunakan Segmentasi Adaptif Otsu,<br/>Cavanagh Arch Index Terkalibrasi, & Triase Klinis Hybrid 5-Fold", subtitle_style))

    story.append(HRFlowable(width="100%", thickness=2, color=PRIMARY, spaceBefore=10, spaceAfter=25))

    # Kotak Metadata & Spesifikasi Proyek
    meta_content = [
        [Paragraph("<b>Domain Keilmuan</b>", body_style), Paragraph("Computer Vision, Digital Image Processing, Biomekanika Medis", body_style)],
        [Paragraph("<b>Metode Utama</b>", body_style), Paragraph("Otsu Thresholding, PCA Orientation, Cavanagh Arch Index, HistGradientBoosting, FootResNet CNN", body_style)],
        [Paragraph("<b>Akurasi Sistem</b>", body_style), Paragraph("<b>85.27%</b> (Terkalibrasi) | <b>84.93% ± 1.64%</b> (Hybrid 5-Fold Zero Leakage)", body_style)],
        [Paragraph("<b>Peningkatan Kalibrasi</b>", body_style), Paragraph("<b>+9.71%</b> dibanding Literatur Konvensional (dari 75.56% melonjak ke 85.27%)", body_style)],
        [Paragraph("<b>Dataset Uji</b>", body_style), Paragraph("896 Citra Tekanan Telapak Kaki (372 Subjek Unik: 317 High Arch, 362 Normal, 217 Flat Foot)", body_style)],
        [Paragraph("<b>Akselerasi Hardware</b>", body_style), Paragraph("GPU NVIDIA GeForce RTX 5050 Laptop GPU (CUDA 13.4, PyTorch, Scikit-Learn)", body_style)],
        [Paragraph("<b>Waktu Eksekusi</b>", body_style), Paragraph("~9.98 detik untuk seluruh 896 citra (~11 ms per citra / Real-Time Screening)", body_style)],
    ]
    meta_table = Table(meta_content, colWidths=[150, 365])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), BG_LIGHT),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 7),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(meta_table)

    story.append(Spacer(1, 35))

    # Kotak Panduan Penggunaan
    note_p = Paragraph(
        "<b>Catatan Presenter:</b> Buku panduan ini disusun sebagai acuan komprehensif untuk presentasi proyek, "
        "sidang seminar, dan pembelaan teknis di hadapan dosen penguji. Memuat seluruh alur pengolahan citra dari prapemrosesan "
        "hingga evaluasi 5-fold, landasan biomekanika, rumus matematis, perbandingan kuantitatif, dan bank jawaban pertanyaan kritis dosen.",
        callout_style
    )
    note_table = Table([[note_p]], colWidths=[515])
    note_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#FEFCBF")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#FAF089")),
        ('PADDING', (0, 0), (-1, -1), 9),
    ]))
    story.append(note_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 2: EXECUTIVE SUMMARY & ROADMAP MATERI PRESENTASI
    # =========================================================================
    story.append(Paragraph("1. EXECUTIVE SUMMARY & ROADMAP PRESENTASI", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>1.1. Latar Belakang Masalah Medis & Kebutuhan Rekayasa</b>", h2_style))
    story.append(Paragraph(
        "Kelainan bentuk telapak kaki seperti <i>Flat Foot</i> (kaki datar) dan <i>High Arch</i> (kaki berongga tinggi) dialami oleh lebih dari 20-25% "
        "populasi dewasa dunia (Aenumulapalli, 2017). Dalam biomekanika gerak, telapak kaki berfungsi vital sebagai penopang beban tubuh, "
        "peredam kejut (<i>shock absorber</i>), dan tuas pengungkit saat melangkah (Herianto & Aminoto, 2013). Ketiadaan lengkungan medial pada flat foot "
        "menghilangkan fungsi tuas pengungkit, memicu nyeri tumit, deformitas postural, serta penurunan drastis pada keseimbangan dinamis tubuh (Ferdita & Sahri, 2024).",
        body_style
    ))
    story.append(Paragraph(
        "Metode diagnosis konvensional memiliki kelemahan mendasar: radiografi X-ray memaparkan radiasi ionisasi dan berbiaya mahal (Zhao et al., 2023), "
        "sedangkan uji cetak basah manual (<i>wet foot test / ink podogram</i>) memiliki akurasi rendah, subjektif, dan rentan distorsi teknis saat penempelan kertas (Umardani et al., 2024). "
        "Penelitian ini menghadirkan sistem perangkat lunak mandiri berbasis pengolahan citra digital terotomatisasi penuh dan terstandarisasi medis.",
        body_style
    ))

    story.append(Paragraph("<b>1.2. Roadmap Struktur Presentasi (Peta Alur Materi)</b>", h2_style))
    roadmap_data = [
        [Paragraph("<b>Bab / Slide</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Topik Pembahasan</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Fokus Pertanyaan Penguji</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [Paragraph("<b>Bab 2</b>", body_style), Paragraph("Anatomi Kaki & Biomekanika Klinis", body_style), Paragraph("Mengapa kelainan lengkungan mempengaruhi keseimbangan dan kelelahan?", body_style)],
        [Paragraph("<b>Bab 3</b>", body_style), Paragraph("Area Deteksi & Protokol Cavanagh", body_style), Paragraph("Mengapa jari kaki wajib dipotong dan bagaimana pembagian area A, B, C?", body_style)],
        [Paragraph("<b>Bab 4</b>", body_style), Paragraph("Karakteristik Dataset Citra (896 citra)", body_style), Paragraph("Bagaimana penanganan zero data leakage antar subjek?", body_style)],
        [Paragraph("<b>Bab 5</b>", body_style), Paragraph("Pipeline Pengolahan Citra Digital (Tahap 1-6)", body_style), Paragraph("Langkah matematis CLAHE, Otsu, PCA, HPP, dan Triseksi.", body_style)],
        [Paragraph("<b>Bab 6</b>", body_style), Paragraph("Breakthrough Kalibrasi Sensor Digital (+9.71%)", body_style), Paragraph("Kenapa ambang literatur 1987 jebol dan harus dikalibrasi ke sensor?", body_style)],
        [Paragraph("<b>Bab 7</b>", body_style), Paragraph("Arsitektur Triase Medis Hybrid 2-Lapis + CNN", body_style), Paragraph("Bagaimana Lapis 1, Lapis 2, dan CNN berkolaborasi memecah keraguan?", body_style)],
        [Paragraph("<b>Bab 8</b>", body_style), Paragraph("Evaluasi Kuantitatif & Validasi 5-Fold Group CV", body_style), Paragraph("Bukti model anti-overfitting, variansi rendah (±1.64%), dan anti-1.0 palsu.", body_style)],
        [Paragraph("<b>Bab 9</b>", body_style), Paragraph("Bank Jawaban Sidang & Daftar Pustaka", body_style), Paragraph("Kiat menjawab pertanyaan jebakan dosen penguji secara meyakinkan.", body_style)],
    ]
    roadmap_table = Table(roadmap_data, colWidths=[65, 200, 250])
    roadmap_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(roadmap_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 3: ANATOMI & BIOMEKANIKA TELAPAK KAKI
    # =========================================================================
    story.append(Paragraph("2. ANATOMI & BIOMEKANIKA TELAPAK KAKI MANUSIA", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>2.1. Struktur Arcus Pedis (Lengkungan Longitudinal Medial)</b>", h2_style))
    story.append(Paragraph(
        "Kaki manusia terdiri atas 26 tulang, 33 sendi, dan lebih dari 100 ligamen serta otot penopang (Umardani et al., 2024). "
        "Struktur utama penentu fungsi biomekanik adalah <i>Medial Longitudinal Arch</i> (MLA), yaitu lengkungan elastis yang membentang dari tulang "
        "tumit (<i>calcaneus</i>), melintasi tulang perahu (<i>navicular</i>), hingga kepala metatarsal pertama bola kaki. "
        "Lengkungan ini berfungsi mendistribusikan beban gravitasi tubuh secara merata ke seluruh bidang tumpuan (Agustina, 2019).",
        body_style
    ))

    # Tabel 3 Tipe Kaki
    foot_types_data = [
        [Paragraph("<b>Tipe Kaki</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Struktur Lengkungan (Arch)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Morfologi Kontak Citra</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Dampak Biomekanis & Klinis</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [
            Paragraph("<b>Normal Foot</b><br/>(Arkus Netral)", body_style),
            Paragraph("Lengkungan memiliki ketinggian ideal. Tendon Achilles membentuk garis lurus 90° terhadap lantai (Lendra, 2020).", body_style),
            Paragraph("Kontak seimbang antara forefoot dan tumit, dihubungkan oleh bidang lateral midfoot berlebar moderat.", body_style),
            Paragraph("Tekanan terbagi merata. Keseimbangan dinamis optimal (r = 0.672) dan stabilitas gerak prima (Ferdita & Sahri, 2024).", body_style)
        ],
        [
            Paragraph("<b>Flat Foot</b><br/>(Pes Planus)", body_style),
            Paragraph("Runtuhnya lengkungan medial (MLA collapse). Tulang navicular jatuh menyentuh landasan (Zhao et al., 2023).", body_style),
            Paragraph("Seluruh telapak menyentuh lantai tanpa celah. Area midfoot (B) melebar drastis mendekati lebar forefoot.", body_style),
            Paragraph("Hilangnya tuas pengungkit tubuh saat melangkah. Memicu kelelahan fisik prematur dan penurunan keseimbangan (r = -0.889) (Herianto & Aminoto, 2013).", body_style)
        ],
        [
            Paragraph("<b>High Arch</b><br/>(Pes Cavus)", body_style),
            Paragraph("Lengkungan medial terlampau tinggi melayang akibat ketegangan fascia plantaris dan deformitas varus (Wicart, 2012).", body_style),
            Paragraph("Midfoot sama sekali tidak menyentuh lantai (Area B mendekati 0 px). Citra biner terputus menjadi dua pulau terpisah.", body_style),
            Paragraph("Beban terkonsentrasi ekstrem hanya pada tumit dan metatarsal. Penurunan peredaman kejut dan instabilitas (r = -0.980) (Ferdita & Sahri, 2024).", body_style)
        ],
    ]
    foot_types_table = Table(foot_types_data, colWidths=[80, 140, 140, 155])
    foot_types_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(foot_types_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>2.2. Hubungan Bentuk Telapak Kaki dengan Kelelahan Fisik & Keseimbangan</b>", h2_style))
    story.append(Paragraph(
        "Penelitian Herianto & Aminoto (2013) dari Jurusan Teknik Industri UGM menguji korelasi bentuk kaki terhadap parameter faal tubuh saat berjalan "
        "di atas <i>treadmill</i>. Disimpulkan bahwa kaki <i>pes planus</i> gagal berfungsi sebagai pengungkit kaku saat fase lepas tumit (<i>heel-off</i>), "
        "menyebabkan otot betis (<i>gastrocnemius</i> dan <i>soleus</i>) bekerja dua kali lebih berat. Hal ini memicu lonjakan signifikan pada denyut jantung dan tekanan darah sistolik. "
        "Sementara itu, penelitian Ferdita & Sahri (2024) pada atlet pesilat membuktikan bahwa kelainan telapak kaki memiliki korelasi negatif yang sempurna "
        "terhadap kemampuan keseimbangan dinamis (Modified Bass Test). Oleh karena itu, skrining bentuk telapak kaki mutlak diperlukan untuk pencegahan cedera muskuloskeletal sejak dini.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 4: KOMPARTEMEN DETEKSI & PROTOKOL STANDAR CAVANAGH
    # =========================================================================
    story.append(Paragraph("3. KOMPARTEMEN DETEKSI & PROTOKOL CAVANAGH", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>3.1. Tiga Kompartemen Deteksi Anatomis</b>", h2_style))
    story.append(Paragraph(
        "Berdasarkan standar biomekanika ortopedi (Cavanagh & Rodgers, 1987; Umardani et al., 2024), badan telapak kaki tanpa jari "
        "dibagi menjadi tiga kompartemen horizontal berukuran sama persis masing-masing sepanjang <b>sepertiga panjang kaki (L/3)</b>:",
        body_style
    ))

    comp_data = [
        [Paragraph("<b>Kompartemen</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Region Anatomi</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Persentase Luas Normal</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Peran Diagnostik Klinis</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [
            Paragraph("<b>Area A</b>", body_style),
            Paragraph("Forefoot (Metatarsal Heads)", body_style),
            Paragraph("45% – 55%", body_style),
            Paragraph("Menopang dorongan propulsi langkah. Luas kontak relatif konstan antar individu.", body_style)
        ],
        [
            Paragraph("<b>Area B</b>", body_style),
            Paragraph("Midfoot (Medial Longitudinal Arch)", body_style),
            Paragraph("10% – 25%", body_style),
            Paragraph("<b>Kunci Diagnostik Utama:</b> Mendeteksi runtuh atau tingginya lengkungan kaki. Mendekati 0 pada High Arch, melompat tinggi pada Flat Foot.", body_style)
        ],
        [
            Paragraph("<b>Area C</b>", body_style),
            Paragraph("Rearfoot / Heel (Calcaneus)", body_style),
            Paragraph("30% – 38%", body_style),
            Paragraph("Menopang beban benturan awal saat tumit menyentuh lantai. Bersifat stabil (Zhao et al., 2023).", body_style)
        ],
    ]
    comp_table = Table(comp_data, colWidths=[70, 150, 110, 185])
    comp_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(comp_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>3.2. Mengapa Jari Kaki Wajib Dieliminasi (Toes Exclusion Protocol)?</b>", h2_style))
    story.append(Paragraph(
        "Salah satu pertanyaan paling sering diajukan oleh dosen penguji adalah: <i>'Mengapa jari kaki tidak dihitung dalam luas kontak?'</i>",
        body_style
    ))
    story.append(Paragraph(
        "<b>Landasan Ilmiah Cavanagh & Rodgers (1987) serta Umardani et al. (2024):</b><br/>"
        "1. <b>Independensi Fungsional:</b> Jari kaki (<i>phalanges</i>) digerakkan oleh otot fleksor intrinsik secara independen dan seringkali mencengkeram "
        "lantai saat berdiri statis. Tekukan jari ini tidak mencerminkan integritas struktur tulang lengkungan kaki.<br/>"
        "2. <b>Variabilitas Tinggi:</b> Posisi jari kaki dapat melebar (<i>abduction</i>) atau menekuk (<i>claw toes</i>) secara tak terduga, yang dapat mendistorsi "
        "pengukuran panjang total kaki ($L$) hingga 10-15%.<br/>"
        "3. <b>Penetapan Batas Metatarsal:</b> Pengukuran panjang telapak kaki ($L$) yang valid secara anatomis ditarik murni dari garis pangkal jari kedua "
        "(sendi metatarsophalangeal) hingga titik terbelakang tumit (*heel center line*).",
        bullet_style
    ))
    story.append(Spacer(1, 5))

    story.append(Paragraph("<b>3.3. Formulasi Matematis Cavanagh Arch Index (AI)</b>", h2_style))
    formula_box = [
        [Paragraph(
            "<font size='11'><b>Arch Index (AI) = Area_B / (Area_A + Area_B + Area_C)</b></font><br/><br/>"
            "Di mana:<br/>"
            "• <b>Area_B</b> : Luas piksel kontak aktif pada sepertiga tengah (Midfoot)<br/>"
            "• <b>Area_A + Area_B + Area_C</b> : Total luas piksel kontak badan kaki tanpa jari<br/>"
            "Nilai AI berkisar antara <b>0.00 hingga ~0.45</b>. Semakin besar nilai AI, semakin datar telapak kaki subjek.",
            ParagraphStyle('F', fontName='Helvetica', fontSize=9, leading=13, alignment=1)
        )]
    ]
    formula_table = Table(formula_box, colWidths=[515])
    formula_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
        ('BOX', (0, 0), (-1, -1), 1.5, SECONDARY),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(formula_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 5: DATASET CITRA & ZERO DATA LEAKAGE
    # =========================================================================
    story.append(Paragraph("4. DATASET & INTEGRITAS DATA (ZERO LEAKAGE)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>4.1. Komposisi dan Distribusi Citra Asli</b>", h2_style))
    story.append(Paragraph(
        "Penelitian ini mengevaluasi <b>896 citra mentah asli</b> yang dihimpun dari <b>372 subjek individu unik</b>. "
        "Distribusi sampel merepresentasikan variasi klinis yang nyata:",
        body_style
    ))

    dataset_dist = [
        [Paragraph("<b>Kelas Kelainan</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Kode Folder</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Jumlah Citra</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Proporsi (%)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Karakteristik Visual Tekanan</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [Paragraph("High Arch (Pes Cavus)", body_style), Paragraph("<code>H/</code>", body_style), Paragraph("317 citra", body_style), Paragraph("35.38%", body_style), Paragraph("Midfoot terputus / hampa kontak", body_style)],
        [Paragraph("Normal Foot", body_style), Paragraph("<code>N/</code>", body_style), Paragraph("362 citra", body_style), Paragraph("40.40%", body_style), Paragraph("Kontak lateral isthmus proporsional", body_style)],
        [Paragraph("Flat Foot (Pes Planus)", body_style), Paragraph("<code>L/</code>", body_style), Paragraph("217 citra", body_style), Paragraph("24.22%", body_style), Paragraph("Kontak medial penuh dan padat", body_style)],
        [Paragraph("<b>TOTAL DATASET</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9)), Paragraph("-", body_style), Paragraph("<b>896 citra</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9)), Paragraph("<b>100.0%</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9)), Paragraph("<b>372 Subjek Unik</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9))],
    ]
    dist_table = Table(dataset_dist, colWidths=[120, 65, 80, 75, 175])
    dist_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor("#EDF2F7")),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(dist_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>4.2. Dua Modalitas Citra: Matras Sensor Digital vs Podogram Kertas</b>", h2_style))
    story.append(Paragraph(
        "Sistem dirancang adaptif terhadap dua modalitas perangkat akuisisi telapak kaki:",
        body_style
    ))
    story.append(Paragraph(
        "1. <b>Matras Sensor Digital (FeetMapping / Podoskop Digital):</b> Menghasilkan citra resolusi tinggi dengan peta warna jet/termal "
        "(merah = tekanan tinggi, biru = tekanan rendah, hitam = latar tanpa tekanan) (Zhao et al., 2023).<br/>"
        "2. <b>Podogram Jejak Tinta / Flatbed Scanner:</b> Menghasilkan citra monokromatik jejak tinta dengan latar belakang kertas putih terang "
        "(Herianto & Aminoto, 2013; Umardani et al., 2024).",
        bullet_style
    ))
    story.append(Spacer(1, 5))

    story.append(Paragraph("<b>4.3. Prinsip Zero Data Leakage (Anti-Hafalan Dataset)</b>", h2_style))
    story.append(Paragraph(
        "<b>Kesalahan Fatal pada Penelitian AI Konvensional:</b> Seringkali peneliti melakukan augmentasi (rotasi/flip) terlebih dahulu "
        "hingga menjadi puluhan ribu file, baru kemudian melakukan <i>train-test split</i> acak. Akibatnya, citra orang yang sama berada di data latih dan data uji "
        "sekaligus, menghasilkan nilai akurasi palsu 99% - 100% (model hanya menghafal bentuk kaki yang sama).",
        body_style
    ))
    story.append(Paragraph(
        "<b>Solusi Integritas Data pada Proyek Ini:</b><br/>"
        "• <b>Dataset Mentah Murni:</b> Seluruh 1.792 file augmentasi fisik statis dieliminasi dari disk. Evaluasi hanya menggunakan 896 citra dasar mentah.<br/>"
        "• <b>Isolasi Berbasis Subjek (Group-Split):</b> Kaki kiri dan kaki kanan dari individu yang sama (misal <code>aiji_foot_L</code> dan <code>aiji_foot_R</code>) "
        "DIKUNCI selalu berada di kelompok yang sama. Data uji dijamin 100% citra orang baru yang tidak pernah dilihat model saat pelatihan.",
        bullet_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 6: PIPELINE PENGOLAHAN CITRA (TAHAP 1 - 3)
    # =========================================================================
    story.append(Paragraph("5. PIPELINE PENGOLAHAN CITRA DIGITAL (BAGIAN 1)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>5.1. Tahap 1: Prapemrosesan Citra & Inversi Latar Adaptif</b>", h2_style))
    story.append(Paragraph(
        "Tantangan utama sistem pengolahan citra universal adalah variasi latar belakang. Citra diproses melalui algoritma adaptif:",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Dekomposisi Grayscale:</b> Citra berwarna RGB dikonversi ke skala abu-abu $I(x,y)$.<br/>"
        "• <b>Deteksi Luminansi Latar Sudut:</b> Nilai rata-rata 4 sudut citra dihitung. Jika $I_{corner} > 127$ (kertas putih), diterapkan inversi $I_{inv} = 255 - I_{gray}$. "
        "Hal ini menjamin objek kaki selalu berwarna putih terang dan latar berwarna hitam gelap.<br/>"
        "• <b>Bilateral Denoising:</b> Filter bilateral mereduksi noise termal sensor tanpa memburamkan garis batas kontur kulit telapak kaki.<br/>"
        "• <b>Peningkatan Kontras CLAHE:</b> CLAHE mempertajam gradasi tekanan di area midfoot yang bertekanan rendah (< 5 kPa).",
        bullet_style
    ))

    story.append(Paragraph("<b>5.2. Tahap 2: Segmentasi Citra Biner Otsu & Morfologi</b>", h2_style))
    story.append(Paragraph(
        "Segmentasi bertujuan memisahkan bidang kontak aktif dari area non-kontak secara otomatis:",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Binarisasi Otsu Otomatis:</b> Menghitung nilai ambang optimal $t^*$ yang memaksimalkan variansi antarkelas $\sigma_B^2(t)$ (Umardani et al., 2024). "
        "Piksel $I(x,y) \ge t^*$ menjadi 1 (putih), lainnya 0 (hitam).<br/>"
        "• <b>Operasi Morfologi Closing:</b> Kernel elips $5 \times 5$ menutup diskontinuitas pori-pori matriks sensor piezoelektrik.<br/>"
        "• <b>Operasi Morfologi Opening:</b> Kernel $3 \times 3$ membuang spikula tajam pada tepi kontur.<br/>"
        "• <b>Ekstraksi Komponen Terhubung Terbesar:</b> Melabeli seluruh pulau biner dan hanya mempertahankan kontur telapak kaki tunggal terbesar.",
        bullet_style
    ))

    story.append(Paragraph("<b>5.3. Tahap 3: Penyelarasan Sumbu Orientasi Menggunakan PCA</b>", h2_style))
    story.append(Paragraph(
        "Pijakan kaki pada alat pemindai seringkali miring secara acak. Agar triseksi panjang kaki ($L/3$) akurat, sumbu longitudinal kaki "
        "wajib ditegakkan lurus vertikal ($90^\circ$):",
        body_style
    ))
    story.append(Paragraph(
        "1. <b>Momen Spasial & Pusat Massa:</b> Dihitung momen orde nol ($m_{00}$) dan orde satu ($m_{10}, m_{01}$) untuk memperoleh koordinat pusat gravitasi $(\bar{x}, \bar{y})$.<br/>"
        "2. <b>Principal Component Analysis (PCA):</b> Dari momen pusat terpusat $\mu'_{20}, \mu'_{02}, \mu'_{11}$, dihitung sudut kemiringan sumbu utama $\theta$:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>&theta; = 0.5 * arctan( 2 * &mu;'<sub>11</sub> / (&mu;'<sub>20</sub> - &mu;'<sub>02</sub>) )</b><br/>"
        "3. <b>Rotasi Afina:</b> Citra dirotasi sebesar $-\theta$ derajat.<br/>"
        "4. <b>Koreksi Upside-Down:</b> Secara antropometri, forefoot selalu lebih lebar dari tumit (Herianto & Aminoto, 2013). "
        "Jika luas belahan atas lebih kecil dari belahan bawah, citra dibalik $180^\circ$ sehingga tumit selalu berada di bawah.",
        bullet_style
    ))

    # Tampilkan gambar visualisasi jika ada
    vis_img_path = os.path.join("output", "visualizations", "vis_aiji_foot_L_11_H.png")
    if os.path.exists(vis_img_path):
        story.append(Spacer(1, 5))
        story.append(Image(vis_img_path, width=515, height=130))
        story.append(Paragraph("<font size='7.5'><i>Gambar 5.1: Hasil Visualisasi Nyata Tahap 1 s.d. Tahap 6 pada Sampel High Arch (vis_aiji_foot_L_11_H.png)</i></font>", ParagraphStyle('Cap', fontName='Helvetica', alignment=1)))

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 7: PIPELINE PENGOLAHAN CITRA (TAHAP 4 - 6)
    # =========================================================================
    story.append(Paragraph("6. PIPELINE PENGOLAHAN CITRA DIGITAL (BAGIAN 2)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>6.1. Tahap 4: Pemisahan Jari Kaki Otomatis (HPP Algorithm)</b>", h2_style))
    story.append(Paragraph(
        "Pemisahan jari kaki dilakukan secara otomatis tanpa intervensi manual menggunakan algoritma <b>Horizontal Projection Profile (HPP)</b>:",
        body_style
    ))
    story.append(Paragraph(
        "• Citra biner yang telah tegak lurus dipindai baris demi baris dari atas ke bawah untuk menghitung jumlah piksel putih horizontal $H(y) = \sum_x B(x, y)$.<br/>"
        "• Profil proyeksi membentuk kurva khas: puncak pertama merepresentasikan jari jemari, diikuti penurunan tajam pada lekukan sela jari (<i>inter-phalangeal groove</i>), "
        "lalu naik kembali secara masif pada bantalan bola kaki (<i>metatarsal heads</i>).<br/>"
        "• Titik minimum lokal pertama pada turunan profil proyeksi ditetapkan sebagai <b>garis batas metatarsal</b>. Seluruh piksel di atas garis batas ini di-masking menjadi 0 (hitam).",
        bullet_style
    ))

    story.append(Paragraph("<b>6.2. Tahap 5: Triseksi Wilayah & Ekstraksi Luas Kontak</b>", h2_style))
    story.append(Paragraph(
        "Setelah area jari kaki dihilangkan, panjang longitudinal badan kaki ($L$) diukur secara presisi dari garis batas metatarsal terdepan "
        "hingga tepi terbelakang tumit (calcaneus) (Umardani et al., 2024):",
        body_style
    ))
    story.append(Paragraph(
        "• Panjang $L$ dibagi menjadi 3 segmen horizontal sama panjang ($L/3$): Area A, Area B, dan Area C.<br/>"
        "• Jumlah piksel putih dihitung pada masing-masing mask region untuk menghasilkan luas $Area_A$, $Area_B$, dan $Area_C$.<br/>"
        "• Nilai Cavanagh Arch Index dihitung: <b>AI = Area_B / (Area_A + Area_B + Area_C)</b>.",
        bullet_style
    ))

    story.append(Paragraph("<b>6.3. Tahap 6: Ekstraksi 9 Parameter Fitur Biomekanik Tingkat Lanjut</b>", h2_style))
    story.append(Paragraph(
        "Selain Arch Index tunggal, sistem mengekstrak 9 parameter morfologi komprehensif untuk mendukung klasifikasi Lapis 2 (Zhao et al., 2023):",
        body_style
    ))

    features_data = [
        [Paragraph("<b>No</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Fitur Biomekanik</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Formulasi Matematis</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Signifikansi Diagnostik Ortopedi</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY))],
        [Paragraph("1", body_style), Paragraph("Arch Index (AI)", body_style), Paragraph("B / (A + B + C)", body_style), Paragraph("Indikator baku kelengkungan medial Cavanagh (1987).", body_style)],
        [Paragraph("2", body_style), Paragraph("Luas Area A (Forefoot)", body_style), Paragraph("Jumlah piksel aktif kompartemen A", body_style), Paragraph("Kapasitas distribusi beban bantalan anterior.", body_style)],
        [Paragraph("3", body_style), Paragraph("Luas Area B (Midfoot)", body_style), Paragraph("Jumlah piksel aktif kompartemen B", body_style), Paragraph("Parameter utama runtuh/tidaknya arkus medial.", body_style)],
        [Paragraph("4", body_style), Paragraph("Luas Area C (Heel)", body_style), Paragraph("Jumlah piksel aktif kompartemen C", body_style), Paragraph("Kapasitas penopang tumit terhadap benturan langkah.", body_style)],
        [Paragraph("5", body_style), Paragraph("Total Luas Kontak (FAC)", body_style), Paragraph("Area_A + Area_B + Area_C", body_style), Paragraph("Menilai bidang kontak penopang beban tubuh (Umardani, 2024).", body_style)],
        [Paragraph("6", body_style), Paragraph("Rasio Forefoot / Heel", body_style), Paragraph("Area_A / Area_C", body_style), Paragraph("Mendeteksi pergeseran titik tumpu anterior-posterior.", body_style)],
        [Paragraph("7", body_style), Paragraph("Chippaux-Smirak Index (CSI)", body_style), Paragraph("Lebar Min B / Lebar Max A", body_style), Paragraph("Sensitif terhadap pelebaran lateral midfoot pada flat foot.", body_style)],
        [Paragraph("8", body_style), Paragraph("Staheli Index (SI)", body_style), Paragraph("Lebar Min B / Lebar Max C", body_style), Paragraph("Rasio klinis standar ortopedi anak dan dewasa.", body_style)],
        [Paragraph("9", body_style), Paragraph("Rasio Kontak Midfoot", body_style), Paragraph("Area_B / Total FAC", body_style), Paragraph("Proporsi beban spesifik pada lengkungan medial.", body_style)],
    ]
    feat_table = Table(features_data, colWidths=[25, 140, 150, 200])
    feat_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(feat_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 8: BREAKTHROUGH KALIBRASI SENSOR DIGITAL (+9.71%)
    # =========================================================================
    story.append(Paragraph("7. BREAKTHROUGH KALIBRASI SENSOR DIGITAL (+9.71%)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>7.1. Mengapa Ambang Batas Literatur 1987 'Jebol' pada Sensor Digital?</b>", h2_style))
    story.append(Paragraph(
        "Penemuan paling signifikan dalam penelitian ini adalah adanya <b>kesenjangan akurasi sebesar +9.71%</b> antara "
        "ambang batas literatur klasik Cavanagh & Rodgers (1987) dengan ambang batas terkalibrasi sensor digital modern. "
        "Ketika ambang literatur ($AI \le 0.21$ dan $AI \ge 0.26$) diuji pada 896 citra, akurasinya hanya mencapai <b>75.56%</b>. "
        "Sebanyak <b>128 kaki normal keliru divonis sebagai flat foot</b>, membuat sensitivitas kelas normal anjlok ke 56.35%.",
        body_style
    ))

    story.append(Paragraph("<b>7.2. Perbedaan Fisis Fundamental: Kertas Tinta vs Sensor Piezoelektrik</b>", h2_style))
    calib_compare = [
        [Paragraph("<b>Parameter Perbandingan</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Podogram Kertas Tinta Basah (Cavanagh 1987)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Sensor Tekanan Digital Modern (Matras Piezoelektrik)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [
            Paragraph("<b>Media Akuisisi</b>", body_style),
            Paragraph("Kertas putih yang dibasahi tinta cap (Herianto & Aminoto, 2013).", body_style),
            Paragraph("Matras array sensor piezoelektrik digital resolusi tinggi (Zhao et al., 2023).", body_style)
        ],
        [
            Paragraph("<b>Sensitivitas Tekanan</b>", body_style),
            Paragraph("Rendah. Tepi lateral midfoot yang menyentuh ringan tidak membekaskan tinta.", body_style),
            Paragraph("Sangat tinggi. Mampu merekam resistansi tegangan mikro bahkan pada tekanan < 5 kPa.", body_style)
        ],
        [
            Paragraph("<b>Dampak pada Area B</b>", body_style),
            Paragraph("Area kontak midfoot (B) tampak sempit/mengecil karena tinta tidak menempel.", body_style),
            Paragraph("Area kontak midfoot (B) terekam utuh dan melebar secara sistemik.", body_style)
        ],
        [
            Paragraph("<b>Distribusi Nilai AI</b>", body_style),
            Paragraph("Rata-rata AI bergeser ke kiri (rentang normal sempit: 0.21 – 0.26).", body_style),
            Paragraph("Rata-rata AI bergeser ke kanan (rentang normal bergeser ke 0.200 – 0.304).", body_style)
        ],
        [
            Paragraph("<b>Akurasi pada Dataset</b>", body_style),
            Paragraph("<b>75.56%</b> (677 benar, 219 salah) — 128 Normal salah diprediksi Flat.", body_style),
            Paragraph("<b>85.27%</b> (764 benar, 132 salah) — <b>Lompatan Akurasi +9.71%</b>.", body_style)
        ],
    ]
    calib_table = Table(calib_compare, colWidths=[120, 195, 200])
    calib_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(calib_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>7.3. Pembuktian Confusion Matrix: Sebelum vs Sesudah Kalibrasi</b>", h2_style))
    cm_boxes = [
        [
            Paragraph("<b>METODE 1: LITERATUR 1987 (75.56%)</b><br/>"
                      "<code>True \\ Pred   High   Norm   Flat</code><br/>"
                      "<code>High Arch    263     30     24</code><br/>"
                      "<code>Normal        30    204    128  <-- 128 salah!</code><br/>"
                      "<code>Flat Foot      0      7    210</code>", code_style),
            Paragraph("<b>METODE 2: TERKALIBRASI (85.27%)</b><br/>"
                      "<code>True \\ Pred   High   Norm   Flat</code><br/>"
                      "<code>High Arch    251     61      5</code><br/>"
                      "<code>Normal        14    311     37  <-- Naik jadi 311!</code><br/>"
                      "<code>Flat Foot      0     15    202</code>", code_style),
        ]
    ]
    cm_table = Table(cm_boxes, colWidths=[255, 260])
    cm_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, 0), colors.HexColor("#FFF5F5")),
        ('BOX', (0, 0), (0, 0), 1, colors.HexColor("#FEB2B2")),
        ('BACKGROUND', (1, 0), (1, 0), colors.HexColor("#F0FFF4")),
        ('BOX', (1, 0), (1, 0), 1, colors.HexColor("#9AE6B4")),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(cm_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 9: ARSITEKTUR TRIASE MEDIS HYBRID 2-LAPIS + CNN
    # =========================================================================
    story.append(Paragraph("8. ARSITEKTUR TRIASE MEDIS HYBRID 2-LAPIS + CNN", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>8.1. Filosofi Triase Medis (Hierarki Penegakan Diagnosis)</b>", h2_style))
    story.append(Paragraph(
        "Dalam aplikasi kecerdasan buatan medis, model <i>pure deep learning</i> (CNN) sering ditolak oleh praktisi klinis karena sifatnya "
        "yang <i>Black-Box</i> tanpa alasan matematis yang dapat diverifikasi dokter. Sebaliknya, rumus aturan deterministik Cavanagh sangat transparan "
        "namun kurang fleksibel pada kasus batas (*borderline*). "
        "Oleh karena itu, dikembangkan **Sistem Triase Medis 2-Lapis + Second Opinion CNN**:",
        body_style
    ))

    hybrid_steps = [
        [Paragraph("<b>Lapis Sistem</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Engine Algoritma</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Mekanisme & Logika Pengambilan Keputusan</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [
            Paragraph("<b>Lapis 1</b><br/>(Dokter Umum)", body_style),
            Paragraph("Deterministic Cavanagh Rule (Terkalibrasi)", body_style),
            Paragraph("Mengevaluasi Arch Index. Jika nilai AI ekstrem ($AI \le 0.18$ atau $AI \ge 0.33$), langsung vonis dengan kepastian tinggi. 100% Explainable & dapat diverifikasi dokter.", body_style)
        ],
        [
            Paragraph("<b>Lapis 2</b><br/>(Dokter Spesialis)", body_style),
            Paragraph("HistGradientBoosting (9 Fitur Biomekanik)", body_style),
            Paragraph("Membaca 9 parameter geometri morfologi. Jika Lapis 1 dan Lapis 2 sepakat dengan keyakinan $\ge 72\%$, keputusan disahkan secara konsensus.", body_style)
        ],
        [
            Paragraph("<b>Lapis 3</b><br/>(Second Opinion)", body_style),
            Paragraph("FootResNet CNN (Residual Vision)", body_style),
            Paragraph("Dipanggil <b>HANYA</b> jika Lapis 1 & Lapis 2 ambigu / kasus perbatasan ($0.28 - 0.31$). Fusi probabilistik Bayesian menggabungkan Lapis 1 (0.35), Lapis 2 (0.35), dan CNN (0.30).", body_style)
        ],
    ]
    hyb_table = Table(hybrid_steps, colWidths=[90, 140, 285])
    hyb_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(hyb_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>8.2. Desain Khusus FootResNet CNN & Asymmetric Medical Loss</b>", h2_style))
    story.append(Paragraph(
        "Untuk model CNN pendukung, diimplementasikan arsitektur **FootResNet** dengan inovasi medis khusus:",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Arsitektur Residual Skip-Connection:</b> Terdiri atas 6 residual blocks murni PyTorch untuk menstabilkan konvergensi gradien dan mencegah performa melompat liar (anti-goyang).<br/>"
        "• <b>Bobot Kelas Penyeimbang (Class Weights):</b> Memberi pembobotan dinamis (1.0 untuk High Arch, 0.88 untuk Normal, 1.45 untuk Flat Foot) guna mengatasi ketimpangan jumlah sampel Flat Foot.<br/>"
        "• <b>Asymmetric Medical Penalty Loss:</b> Menambahkan penalti khusus <b>3.0x lipat</b> jika terjadi kesalahan fatal kebalikan (Flat Foot salah ditebak High Arch atau sebaliknya). "
        "Hal ini mendidik model agar lebih takut melakukan kesalahan fatal dibanding salah mengklasifikasikan ke kelas Normal.",
        bullet_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 10: HASIL EVALUASI KUANTITATIF (BENCHMARK 4 METODE)
    # =========================================================================
    story.append(Paragraph("9. HASIL EVALUASI KUANTITATIF & BENCHMARK", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>9.1. Tabel Rekapitulasi Kinerja Komparasi Multi-Metode</b>", h2_style))
    story.append(Paragraph(
        "Evaluasi dilakukan terhadap seluruh 896 citra mentah asli. Tabel berikut membuktikan keunggulan sistem yang dikembangkan:",
        body_style
    ))

    bench_data = [
        [Paragraph("<b>Metode Pengujian</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Akurasi (%)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Sampel Benar</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Macro Recall</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Macro Specificity</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Macro Precision</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY)),
         Paragraph("<b>Macro F1-Score</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=8.5, textColor=PRIMARY))],
        [Paragraph("Metode 1: Literatur Cavanagh (1987)", body_style), Paragraph("75.56%", body_style), Paragraph("677 / 896", body_style), Paragraph("78.70%", body_style), Paragraph("88.50%", body_style), Paragraph("77.47%", body_style), Paragraph("75.48%", body_style)],
        [Paragraph("<b>Metode 2: Sensor Digital Terkalibrasi</b>", body_style), Paragraph("<b>85.27%</b>", body_style), Paragraph("<b>764 / 896</b>", body_style), Paragraph("86.06%", body_style), Paragraph("92.39%", body_style), Paragraph("85.96%", body_style), Paragraph("85.64%", body_style)],
        [Paragraph("Metode 3: Ensemble ML (9 Fitur)", body_style), Paragraph("85.94%", body_style), Paragraph("770 / 896", body_style), Paragraph("86.88%", body_style), Paragraph("92.77%", body_style), Paragraph("86.01%", body_style), Paragraph("86.35%", body_style)],
        [Paragraph("<b>Solusi Final: Hybrid 5-Fold Group CV</b>", body_style), Paragraph("<b>84.93% ± 1.64%</b>", body_style), Paragraph("<b>761 / 896</b>", body_style), Paragraph("85.47%", body_style), Paragraph("92.17%", body_style), Paragraph("85.58%", body_style), Paragraph("85.29%", body_style)],
    ]
    bench_table = Table(bench_data, colWidths=[140, 65, 65, 60, 65, 60, 60])
    bench_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor("#F0FFF4")),
        ('BACKGROUND', (0, 3), (-1, 3), colors.HexColor("#EBF8FF")),
        ('PADDING', (0, 0), (-1, -1), 4.5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(bench_table)
    story.append(Spacer(1, 10))

    # Sematkan grafik perbandingan jika tersedia
    comp_graph_path = os.path.join("output", "reports", "comparison_methods.png")
    if os.path.exists(comp_graph_path):
        story.append(Image(comp_graph_path, width=420, height=190))
        story.append(Paragraph("<font size='7.5'><i>Gambar 9.1: Grafik Komparasi Akurasi Multi-Metode pada 896 Citra Tekanan Plantar</i></font>", ParagraphStyle('Cap', fontName='Helvetica', alignment=1)))

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 11: VALIDASI ILMIAH 5-FOLD GROUP CROSS VALIDATION
    # =========================================================================
    story.append(Paragraph("10. VALIDASI ILMIAH 5-FOLD GROUP CV", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>10.1. Mengapa Validasi 5-Fold Group CV Wajib Dilakukan?</b>", h2_style))
    story.append(Paragraph(
        "Dalam banyak publikasi kecerdasan buatan, model seringkali hanya diuji pada 1 kali pembagian acak (misal 70:30). "
        "Hal ini menghasilkan bias statistik yang tinggi: jika kebetulan data uji berkarakteristik mudah, akurasi melonjak hingga 91% atau bahkan 1.0 palsu. "
        "Dengan <b>5-Fold Group Cross Validation</b>, seluruh 896 citra dibagi menjadi 5 lipatan independen berdasarkan ID Subjek (372 individu). "
        "Setiap sampel diuji secara bergiliran saat menjadi data uji out-of-fold yang 100% belum pernah dilihat model.",
        body_style
    ))

    story.append(Paragraph("<b>10.2. Rincian Kinerja Setiap Lipatan (Fold 1 s.d. Fold 5)</b>", h2_style))
    fold_data = [
        [Paragraph("<b>Iterasi Evaluasi</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Lapis 1 (Cavanagh)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Lapis 2 (Ensemble ML)</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Solusi Final Hybrid</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Status Stabilitas</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [Paragraph("Fold [1/5]", body_style), Paragraph("85.56%", body_style), Paragraph("78.89%", body_style), Paragraph("<b>83.33%</b>", body_style), Paragraph("Terkonfirmasi", body_style)],
        [Paragraph("Fold [2/5]", body_style), Paragraph("86.03%", body_style), Paragraph("86.03%", body_style), Paragraph("<b>86.59%</b>", body_style), Paragraph("Terkonfirmasi", body_style)],
        [Paragraph("Fold [3/5]", body_style), Paragraph("85.47%", body_style), Paragraph("84.36%", body_style), Paragraph("<b>85.47%</b>", body_style), Paragraph("Terkonfirmasi", body_style)],
        [Paragraph("Fold [4/5]", body_style), Paragraph("82.68%", body_style), Paragraph("82.68%", body_style), Paragraph("<b>82.68%</b>", body_style), Paragraph("Terkonfirmasi", body_style)],
        [Paragraph("Fold [5/5]", body_style), Paragraph("86.59%", body_style), Paragraph("83.24%", body_style), Paragraph("<b>86.59%</b>", body_style), Paragraph("Terkonfirmasi", body_style)],
        [Paragraph("<b>RATA-RATA GABUNGAN</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9)),
         Paragraph("<b>85.27% ± 1.35%</b>", body_style), Paragraph("<b>83.04% ± 2.37%</b>", body_style), Paragraph("<b>84.93% ± 1.64%</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)), Paragraph("<b>Sangat Stabil (Anti-Goyang)</b>", body_style)],
    ]
    fold_table = Table(fold_data, colWidths=[95, 105, 105, 105, 105])
    fold_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor("#EBF8FF")),
        ('PADDING', (0, 0), (-1, -1), 4.5),
        ('ALIGN', (1, 1), (-1, -1), 'CENTER'),
    ]))
    story.append(fold_table)
    story.append(Spacer(1, 10))

    # Sematkan grafik confusion matrix 5-fold jika tersedia
    cm5_graph_path = os.path.join("output", "reports", "confusion_matrix_hybrid_5fold.png")
    if os.path.exists(cm5_graph_path):
        story.append(Image(cm5_graph_path, width=420, height=195))
        story.append(Paragraph("<font size='7.5'><i>Gambar 10.1: Confusion Matrix Out-of-Fold 896 Citra pada Solusi Final Hybrid 5-Fold (Zero Data Leakage)</i></font>", ParagraphStyle('Cap', fontName='Helvetica', alignment=1)))

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 12: ANALISIS KELAS & PROFIL KEAMANAN MEDIS
    # =========================================================================
    story.append(Paragraph("11. ANALISIS KELAS & KEAMANAN MEDIS KLINIS", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>11.1. Mengapa High Arch Berakurasi ~90-95% Sedangkan Normal & Flat Foot ~80-85%?</b>", h2_style))
    story.append(Paragraph(
        "Pertanyaan ini merupakan salah satu materi paling krusial dalam sidang. Tiga argumen ilmiah penjelasannya:",
        body_style
    ))
    story.append(Paragraph(
        "1. <b>Diskontinuitas Morfologi Citra (Fitur Ekstrem):</b> Pada kaki High Arch, lengkungan medial melayang tinggi di atas matras sehingga Area B bernilai mendekati nol ($B \approx 0$). "
        "Citra biner terputus menjadi dua pulau terpisah (forefoot dan tumit). Nilai Arch Index anjlok ke $0.00 - 0.15$, jauh di bawah ambang batas $0.200$. "
        "Komputer mengenali pola ini dengan kepastian mutlak tanpa adanya area abu-abu.<br/>"
        "2. <b>Kontinum Biomekanis (Gray Zone Normal vs Flat Foot):</b> Transisi antara kaki Normal dan Flat Foot bersifat kontinum anatomis berkelanjutan, bukan biner kaku. "
        "Pada penderita <i>Flexible Flat Foot Derajat 1</i>, saat menumpu beban telapaknya sedikit kolaps menyerupai orang normal bertubuh gemuk (BMI tinggi) (Herianto & Aminoto, 2013). "
        "Nilai Arch Index kedua kelompok ini berhimpitan pada rentang $AI = 0.28 - 0.31$.<br/>"
        "3. <b>Ketidakseimbangan Jumlah Dataset (Class Imbalance):</b> Sampel Flat Foot berjumlah 217 citra, lebih sedikit dibanding Normal (362) dan High Arch (317). "
        "Setiap kesalahan 15 sampel langsung menurunkan persentase metrik Flat Foot secara lebih sensitif.",
        bullet_style
    ))

    story.append(Paragraph("<b>11.2. Profil Keamanan Klinis (Medical Safety Profile)</b>", h2_style))
    story.append(Paragraph(
        "Dalam rekayasa biomedis, jenis kesalahan klasifikasi memiliki bobot risiko yang berbeda:",
        body_style
    ))

    safety_data = [
        [Paragraph("<b>Tipe Kesalahan Prediksi</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Jumlah Kasus</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Tingkat Risiko Medis</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)),
         Paragraph("<b>Analisis & Mitigasi Klinis</b>", ParagraphStyle('H', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY))],
        [
            Paragraph("<b>Normal ↔ Flat Foot</b>", body_style),
            Paragraph("54 sampel (6.0%)", body_style),
            Paragraph("<font color='#D69E2E'><b>Rendah (Borderline)</b></font>", body_style),
            Paragraph("Dapat ditoleransi sebagai zona transisi derajat 1. Pasien cukup disarankan pemantauan insole berkala.", body_style)
        ],
        [
            Paragraph("<b>Normal ↔ High Arch</b>", body_style),
            Paragraph("76 sampel (8.4%)", body_style),
            Paragraph("<font color='#D69E2E'><b>Rendah (Borderline)</b></font>", body_style),
            Paragraph("Terjadi pada subjek normal ramping yang memiliki area lateral midfoot sangat tipis.", body_style)
        ],
        [
            Paragraph("<b>Flat Foot → High Arch</b><br/>(Kesalahan Fatal Ekstrem)", body_style),
            Paragraph("<b>HANYA 1 SAMPEL</b><br/>(0.4% dari Flat Foot)", body_style),
            Paragraph("<font color='#E53E3E'><b>Sangat Kritis</b></font>", body_style),
            Paragraph("<b>Keberhasilan Utama Sistem:</b> Kesalahan fatal kebalikan kutub ditekan hingga mendekati nol berkat <i>Asymmetric Loss Penalty</i> 3.0x lipat.", body_style)
        ],
    ]
    safety_table = Table(safety_data, colWidths=[130, 85, 100, 200])
    safety_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('BACKGROUND', (0, 3), (-1, 3), colors.HexColor("#FFF5F5")),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(safety_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 13: BANK JAWABAN SIDANG & DAFTAR PUSTAKA
    # =========================================================================
    story.append(Paragraph("12. BANK JAWABAN SIDANG & DAFTAR PUSTAKA", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY, spaceBefore=2, spaceAfter=10))

    story.append(Paragraph("<b>12.1. Panduan Menjawab Pertanyaan Kritis Dosen Penguji (Defense Guide)</b>", h2_style))

    qa_list = [
        ("Q1: Mengapa tidak pakai Deep Learning (CNN) murni saja dari awal?",
         "A1: Karena CNN bersifat black-box dan berisiko halusinasi pada dataset medis kecil. Dokter membutuhkan parameter matematis yang dapat diverifikasi (Explainable AI). Sistem hybrid kami menyelesaikan 80% kasus jelas menggunakan aturan Cavanagh, dan hanya memanggil CNN sebagai penengah second opinion."),
        ("Q2: Kenapa akurasi literatur Cavanagh hanya 75.56%? Apakah rumusnya salah?",
         "A2: Rumus Cavanagh benar, namun nilai ambangnya (0.21/0.26) dirumuskan tahun 1987 menggunakan kertas cetak tinta basah. Sensor piezoelektrik modern jauh lebih sensitif merekam tekanan tipis di midfoot sehingga luas B membesar. Kalibrasi batas ke 0.200/0.304 mengembalikan akurasi ke 85.27% (+9.71%)."),
        ("Q3: Mengapa akurasi akhir 84.93%, bukan 95% atau 99% seperti paper lain?",
         "A3: Akurasi 99% pada paper lain seringkali akibat data leakage (gambar diaugmentasi dulu baru displit). Angka 84.93% ± 1.64% kami adalah hasil murni 5-Fold Group CV pada 372 subjek independen (zero leakage). Di dunia medis ortopedi nyata, akurasi 85% dengan variansi rendah adalah hasil yang sangat prima dan jujur."),
    ]

    for q, a in qa_list:
        story.append(Paragraph(f"<b>{q}</b>", ParagraphStyle('Q', fontName='Helvetica-Bold', fontSize=9, textColor=PRIMARY)))
        story.append(Paragraph(a, ParagraphStyle('A', fontName='Helvetica', fontSize=8.5, leading=12, textColor=TEXT_DARK, leftIndent=10, spaceAfter=6)))

    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>12.2. Daftar Pustaka Rujukan Utama</b>", h2_style))

    refs = [
        "Cavanagh, P. R., & Rodgers, M. M. (1987). The arch index: A useful measure from footprints. <i>Journal of Biomechanics</i>, 20(5), 547–551.",
        "Ferdita, A. A., & Sahri. (2024). Hubungan Keseimbangan Dinamis Dengan Bentuk Cetakan Telapak Kaki Pada Pesilat Pesantren Al-Asror Semarang. <i>Journal of S.P.O.R.T</i>, 8(2), 703–715.",
        "Herianto, & Aminoto, B. (2013). Analisis Pengaruh Bentuk Telapak Kaki Terhadap Kelelahan Fisik. <i>Jurnal Teknosains</i>, 2(2), 147–153.",
        "Umardani, Y., Wibowo, D. B., Suprihanto, A., & Basyith, M. R. A. (2024). Development of Footprint Analysis Software Using the Cavanagh Arch Index Method Based on a MATLAB GUI. <i>ROTASI</i>, 26(4), 13–26.",
        "Zhao, Y., Zhou, J., Qiu, F., Liao, X., Jiang, J., Chen, H., Lin, X., Hu, Y., He, J., & Chen, J. (2023). A deep learning method for foot-type classification using plantar pressure images. <i>Frontiers in Bioengineering and Biotechnology</i>, 11, 1239246.",
    ]

    for r in refs:
        story.append(Paragraph(f"• {r}", ParagraphStyle('Ref', fontName='Helvetica', fontSize=8, leading=11, textColor=TEXT_DARK, leftIndent=12, spaceAfter=3)))

    # Build PDF using NumberedCanvas
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[SUCCESS] Guidebook PDF successfully generated at: {output_pdf_path}")


if __name__ == '__main__':
    target_pdf = r"c:\Project\Image Processing\GUIDEBOOK_PRESENTASI_PROYEK.pdf"
    build_guidebook_pdf(target_pdf)
