# Klasifikasi Kematangan Rambutan (HSV + GLCM + LBP, SVM)
Kelompok 6 PCD-B, Universitas Trunojoyo Madura.

Kelas: Mentah, Setengah Matang, Matang, Busuk.

## Isi
- `Klasifikasi_Rambutan.ipynb` : training dan evaluasi (Google Colab)
- `features.py` : ekstraksi fitur (resize, blur, segmentasi Otsu pada Saturation, HSV, GLCM, LBP)
- `app.py` : demo Streamlit
- `model_rambutan.joblib` : model SVM terlatih
- `requirements.txt`

## Menjalankan demo
```
pip install -r requirements.txt
streamlit run app.py
```
Upload foto rambutan, aplikasi menampilkan hasil segmentasi dan prediksi kelas.

## Dataset
Isi tautan dataset di sini.

## Pembaruan kamera (v6.1)
- Pembacaan gambar kamera/upload menggunakan Pillow dan koreksi orientasi EXIF.
- Ditambahkan crop persegi terpusat yang dapat diatur sebelum ekstraksi fitur. Ini membantu mendekatkan input kamera ke data training yang dipotong berdasarkan bounding box.
- Ditambahkan peringatan jika hasil segmentasi terlalu kecil atau mencakup hampir seluruh gambar.

Catatan: crop tengah merupakan bantuan ROI, bukan detektor objek otomatis. Pastikan rambutan berada di tengah area kamera. Model SVM dan definisi fitur tetap dipertahankan agar tidak terjadi ketidaksesuaian fitur akibat perubahan tanpa pelatihan ulang.
