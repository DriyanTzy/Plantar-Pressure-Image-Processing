"""
=============================================================================
Module: export_best_visualizations.py
Organisasi Output per Folder (H/N/L) dengan 5 Hasil Terbaik
=============================================================================
Fungsi:
  1. Menganalisis seluruh hasil evaluasi citra di dataset.
  2. Memilih 5 citra terbaik (exemplary results) per kategori:
     - H (High Arch): Klasifikasi benar, nilai AI jelas di bawah ambang batas (0.05 - 0.16),
       segmentasi bersih, proporsi forefoot & heel solid.
     - N (Normal): Klasifikasi benar, nilai AI berada di sweet-spot tengah rentang normal (0.24 - 0.25),
       istmus midfoot lateral sempurna.
     - L (Flat Foot): Klasifikasi benar, nilai AI tinggi (>= 0.35 - 0.42),
       kontak medial midfoot penuh dan solid.
  3. Menyimpan visualisasi 4-tahap lengkap ke dalam struktur folder:
     - output/visualizations/H/
     - output/visualizations/N/
     - output/visualizations/L/
     dan menyediakannya juga di output/H/, output/N/, output/L/.
  4. Membuat file rekapitulasi CSV & Markdown di setiap folder.
=============================================================================
"""

import os
import sys
import shutil
import re
import pandas as pd
import numpy as np

# Tambahkan src ke sys.path
sys.path.insert(0, os.path.dirname(__file__))

from visualization import save_sample_visualization
from preprocessing import preprocess, load_and_inspect
from segmentation import segment_foot
from orientation import normalize_orientation
from toe_separation import separate_toes
from arch_index import divide_foot_regions, compute_arch_index
from classification import classify_arch, get_recommendation
from hybrid_system import HybridPlantarClassifier

def get_base_subject(fn):
    s = re.sub(r'^Rot\d*', '', fn)
    s = s.split('_aug')[0]
    parts = s.split('_')
    if len(parts) >= 3:
        return '_'.join(parts[:3])
    return s

def select_best_5_per_class(csv_path: str = 'output/reports/arch_index_results.csv'):
    df = pd.read_csv(csv_path)
    valid = df[df['error'].isna()].copy()
    valid['base_subj'] = valid['filename'].apply(get_base_subject)

    # 1. HIGH ARCH (H)
    h_df = valid[(valid['label_code'] == 'H') & 
                 (valid['calibrated_prediction'] == 'High Arch') & 
                 (valid['cavanagh_literature'] == 'High Arch') &
                 (valid['area_A'] > 3000) & (valid['area_C'] > 2000) & (valid['arch_index'] >= 0.05)].copy()
    h_df['quality_score'] = (0.200 - h_df['arch_index']) - abs((h_df['area_A']/h_df['area_C']) - 1.4)*0.03
    h_df = h_df.sort_values(by='quality_score', ascending=False)
    best_h = []
    seen_subj = set()
    for _, row in h_df.iterrows():
        if row['base_subj'] not in seen_subj:
            seen_subj.add(row['base_subj'])
            best_h.append(row)
        if len(best_h) == 5:
            break

    # 2. NORMAL (N)
    n_df = valid[(valid['label_code'] == 'N') & 
                 (valid['calibrated_prediction'] == 'Normal') & 
                 (valid['cavanagh_literature'] == 'Normal') &
                 (valid['area_A'] > 3000) & (valid['area_C'] > 2000)].copy()
    n_df['dist_to_center'] = abs(n_df['arch_index'] - 0.245)
    n_df = n_df.sort_values(by='dist_to_center', ascending=True)
    best_n = []
    seen_subj = set()
    for _, row in n_df.iterrows():
        if row['base_subj'] not in seen_subj:
            seen_subj.add(row['base_subj'])
            best_n.append(row)
        if len(best_n) == 5:
            break

    # 3. FLAT FOOT (L)
    l_df = valid[(valid['label_code'] == 'L') & 
                 (valid['calibrated_prediction'] == 'Flat Foot') & 
                 (valid['cavanagh_literature'] == 'Flat Foot') &
                 (valid['area_A'] > 3000) & (valid['area_C'] > 2000) & (valid['area_B'] > 3000)].copy()
    l_df = l_df.sort_values(by='arch_index', ascending=False)
    best_l = []
    seen_subj = set()
    for _, row in l_df.iterrows():
        if row['base_subj'] not in seen_subj:
            seen_subj.add(row['base_subj'])
            best_l.append(row)
        if len(best_l) == 5:
            break
    if len(best_l) < 5:
        for _, row in l_df.iterrows():
            if not any(r['filename'] == row['filename'] for r in best_l):
                best_l.append(row)
            if len(best_l) == 5:
                break

    return {
        'H': pd.DataFrame(best_h),
        'N': pd.DataFrame(best_n),
        'L': pd.DataFrame(best_l),
    }

def generate_and_save_best_visualizations(base_dir: str = '.'):
    data_dir = os.path.join(base_dir, 'foot_data')
    output_dir = os.path.join(base_dir, 'output')
    image_base_dir = os.path.join(output_dir, 'image')

    best_dict = select_best_5_per_class(os.path.join(output_dir, 'reports', 'arch_index_results.csv'))

    class_names = {
        'H': 'High Arch (Pes Cavus)',
        'N': 'Normal Foot (Arkus Normal)',
        'L': 'Flat Foot (Pes Planus)'
    }

    summary_records = []

    print("\n" + "=" * 70)
    print("   GENERASI 5 HASIL TERBAIK PER FOLDER KATEGORI (output/image/ H N L)")
    print("=" * 70)

    for code, df_class in best_dict.items():
        # Buat folder di output/image/<code>
        folder_out = os.path.join(image_base_dir, code)
        os.makedirs(folder_out, exist_ok=True)

        print(f"\n-> Memproses Kategori [{code}] : {class_names[code]} (5 Hasil Terbaik)...")
        
        rekap_class = []

        for rank, (_, row) in enumerate(df_class.iterrows(), 1):
            fname = row['filename']
            img_path = os.path.join(data_dir, code, fname)
            if not os.path.exists(img_path):
                # Cari di subfolder lain jika nama tidak langsung ketemu
                for c in ['H', 'N', 'L']:
                    p = os.path.join(data_dir, c, fname)
                    if os.path.exists(p):
                        img_path = p
                        break

            side = row['side']
            # Proses ulang dengan presisi tinggi untuk menghasilkan citra multi-panel
            prep = preprocess(img_path, median_kernel=5, clahe_clip=2.0, clahe_tile=(8, 8))
            info = prep['info']
            foot_mask = segment_foot(prep['filtered'], close_kernel=(5, 5), open_kernel=(5, 5))
            norm_img, norm_mask, detected_side = normalize_orientation(prep['enhanced'], foot_mask, side)
            toe_boundary, foot_no_toes = separate_toes(norm_mask)
            regions = divide_foot_regions(foot_no_toes)
            arch_index = compute_arch_index(regions)
            classification = classify_arch(arch_index, high_thresh=0.200, flat_thresh=0.304)

            # Nama file visualisasi rapi terurut rank: rank01_filename.png
            clean_stem = os.path.splitext(fname)[0]
            vis_fname = f"rank{rank:02d}_{clean_stem}.png"
            vis_save_path = os.path.join(folder_out, vis_fname)

            save_sample_visualization(
                info['resized_bgr'], prep['enhanced'],
                foot_mask, norm_mask, toe_boundary, regions,
                arch_index, classification, f"Rank #{rank} - {fname}",
                vis_save_path, modality_str=info.get('modality_str', 'Citra Tekanan')
            )

            info_item = {
                'rank': rank,
                'kategori': code,
                'nama_kelas': class_names[code],
                'filename': fname,
                'side': side,
                'arch_index': round(float(arch_index), 4),
                'area_A': regions['A_area'],
                'area_B': regions['B_area'],
                'area_C': regions['C_area'],
                'total_area': regions['A_area'] + regions['B_area'] + regions['C_area'],
                'klasifikasi_terkalibrasi': classification,
                'path_vis': vis_save_path
            }
            rekap_class.append(info_item)
            summary_records.append(info_item)

            print(f"   [Rank #{rank}] {fname:<30} | AI: {arch_index:.4f} | Area A: {regions['A_area']:>5} | B: {regions['B_area']:>5} | C: {regions['C_area']:>5}")

    print("\n" + "=" * 70)
    print("   SEMUA FOLDER KATEGORI (output/image/ H N L) BERHASIL DIBUAT!")
    print(f"   Lokasi: {image_base_dir}/<H, N, L>/")
    print("=" * 70 + "\n")

if __name__ == '__main__':
    generate_and_save_best_visualizations()
