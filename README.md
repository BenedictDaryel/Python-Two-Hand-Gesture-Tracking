Two Hand Gesture Tracking with Swipe and Zoom In-Out
Proyek pelacakan Dua Tangan sekaligus untuk mengontrol Swipe dan Zoom in-out secara real-time menggunakan MediaPipe Hands, OpenCV, NumPy, dan Pygame.

Sebelum Menjalankan Skrip :
1. Gunakan Python 3.10 atau 3.11: Disarankan memakai virtual environment baru agar mediapipe, opencv-python, numpy, dan pygame terpasang tanpa konflik versi.
2. Install library di terminal:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Windows (CMD)
   .venv\Scripts\activate.bat

   pip install opencv-python mediapipe numpy pygame

Catatan :
Sesuaikan indeks kamera 0 untuk webcam laptop, 1 untuk kamera eksternal dan tutup aplikasi lain yang memakai kamera.

Sesuaikan batas sensitivitas swipe dan zoom in-out agar gerakan terasa pas sesuai dengan frame kamera masing-masing dan tidak terlalu sensitif.

Jika jumlah partikel/objek visual cukup banyak, turunkan nilainya bila FPS terasa berat.
