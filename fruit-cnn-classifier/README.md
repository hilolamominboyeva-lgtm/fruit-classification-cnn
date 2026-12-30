# FruitVision — CNN bilan mevalarni tasniflash

Olma, banan va apelsin rasmlarini konvolyutsion neyron tarmoq (CNN) yordamida tasniflaydigan, o‘qitish skripti va Streamlit web-ilovasi bilan tayyor loyiha.

## Imkoniyatlar

- PyTorch’da yozilgan to‘rt konvolyutsion blokli CNN.
- Train vaqtida rasmni aylantirish va rang augmentatsiyasi.
- Train/validation/test bo‘linishi, AdamW, learning-rate scheduler va early stopping.
- Validation loss bo‘yicha eng yaxshi modelni saqlash va test to‘plamida yakuniy baholash.
- PNG/JPG yuklash, sinflar bo‘yicha ehtimollar va ishonch darajasini ko‘rsatuvchi web-interfeys.
- Moslashuvchan, o‘zbek tilidagi interfeys: navigatsiya paneli, rasm yuklash maydoni, natija kartasi va mobil ekranlarga mos dizayn.
- CUDA mavjud bo‘lsa GPU, aks holda CPU’da ishlash.

## 1. Muhitni sozlash

PowerShell’da:

```powershell
cd "H:\ML course\fruit-cnn-classifier"
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch’ning CUDA versiyasi GPU drayveriga qarab farq qiladi. Yuqoridagi `pip install` CPU uchun standart to‘plamni o‘rnatadi; GPU ishlatmoqchi bo‘lsangiz PyTorch’ning rasmiy o‘rnatish sahifasida qurilmangiz uchun buyruqni tanlang.

## 2. Datasetni joylash

Rasmlarni ImageFolder tuzilmasida joylang. `apple`, `banana`, `orange` nomlari aynan kichik harfda bo‘lishi kerak:

```text
data/raw/
├── apple/     # olma rasmlari
├── banana/    # banan rasmlari
└── orange/    # apelsin rasmlari
```

JPG, JPEG va PNG rasmlari qo‘llanadi. Har bir sinfga kamida 100 ta xilma-xil, yorlig‘i to‘g‘ri rasm tavsiya etiladi. Sinflar sonini muvozanatli saqlang; aynan bir xil yoki deyarli bir xil rasmlar natijani sun’iy oshirishi mumkin. Dataset bu repoga qo‘shilmaydi.

## 3. Modelni o‘qitish

Loyiha ildizida:

```powershell
python -m src.train --data data/raw --epochs 20 --batch-size 32
```

Parametrlar: `--epochs`, `--batch-size`, `--lr`, `--seed`, `--patience`, `--data`. O‘qitish progressi terminalda chiqadi. Eng yaxshi checkpoint `models/fruit_cnn.pth`, epoch tarixi, test accuracy, har sinf uchun precision/recall/F1 va confusion matrix `reports/metrics.json` ichiga yoziladi. Test rasmlari bo‘yicha haqiqiy va taxmin qilingan sinflar `reports/test_predictions.csv` fayliga yoziladi.

## 4. Web-ilovani ishga tushirish

```powershell
.\run_app.ps1
```

Brauzerda ochilgan sahifaga JPG yoki PNG rasm yuklang. Model topilmasa, interfeysda o‘qitish buyrug‘i ko‘rsatiladi.

## Loyiha tuzilmasi

```text
app.py             # Streamlit web-ilova
src/model.py       # CNN arxitekturasi
src/data.py        # Dataset tekshiruvi va DataLoader'lar
src/train.py       # Modelni o‘qitish va baholash
data/raw/          # Uchta sinf papkasi uchun joy
models/            # Saqlangan checkpoint
reports/           # O‘qitish metrikalari
```

## Izoh

Model faqat o‘qitilgan rasm datasetining ko‘rinishlariga yaxshi moslashadi. Yorug‘lik, fon, meva navi va kamera o‘zgarishi aniqlikka ta’sir qiladi. Interfeysda ko‘rsatilgan foiz modelning softmax ishonch bahosi bo‘lib, kalibrlangan statistik kafolat emas.
