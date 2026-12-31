# Eye Detector - تشخیص لحظه‌ای وضعیت چشم

![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)

تشخیص لحظه‌ای وضعیت چشم (باز/بسته) با استفاده از وب‌کم، MediaPipe Face Landmarker و رابط کاربری PySide6.

## ویژگی‌ها

- **تشخیص لحظه‌ای چشم**: تشخیص независиمن وضعیت چپ و راست چشم (باز/بسته/نامشخص)
- **محاسبه نسبت ابعاد چشم (EAR)**: اندازه‌گیری دقیق با استفاده از 6 نشانگر چهره برای هر چشم
- **شمارش چشمک**: ردیابی تعداد چشمک‌ها در طول جلسه
- **مدت بسته بودن چشم**: اندازه‌گیری مدت زمان بسته ماندن چشم (مفید برای تشخیص خواب‌آلودگی)
- **کالیبراسیون تطبیقی**: تنظیم آستانه‌ها بر اساس ویژگی‌های چشم کاربر
- **رابط کاربری مدرن**: رابط PySide6 تمیز با پیش‌نمایش زنده وب‌کم
- **پشتیبانی از چندین دوربین**: امکان تعویض بین دوربین‌های موجود
- **تنظیم حساسیت**: تنظیم دقیق آستانه‌های تشخیص در لحظه
- **میانبرهای کیبورد**: دسترسی سریع به توابع رایج
- **چندپلتفرمی**: کار می‌کند در لینوکس، مک‌او‌اس و ویندوز

## پیش‌نیازها

- Python 3.11+
- وب‌کم
- پردازش مبتنی بر CPU (GPU لازم نیست)

### وابستگی‌های سیستمی (دبیان/اوبونتو)
```bash
sudo apt-get update && sudo apt-get install -y \
    python3-venv \
    python3-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    v4l-utils
```

## نصب

### ۱. کلون کردن مخزن
```bash
git clone https://github.com/yo-meiti/eye-detector.git
cd eye-detector
```

### ۲. ایجاد محیط مجازی
```bash
python3 -m venv venv
source venv/bin/activate  # در ویندوز: venv\Scripts\activate
```

### ۳. نصب وابستگی‌ها
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### ۴. دانلود مدل MediaPipe
مدل نشانگر چهره (~۳.۷ مگابایت) به صورت خودکار در اولین اجرا دانلود می‌شود، یا می‌توانید به صورت دستی دانلود کنید:

```bash
mkdir -p assets
wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -O assets/face_landmarker.task
```

یا از اسکریپت دانلودر استفاده کنید:
```bash
python download_model.py
```

## استفاده

### حالت GUI (پیش‌فرض)
```bash
python main.py
```

### حالت خط فرمان
```bash
# اجرا در حالت CLI (بدون GUI)
python main.py --cli

# اجرا با پنجره ویدیو در حالت CLI
python main.py --cli --show

# استفاده از دوربین خاص
python main.py --cli --camera 1

# فقط کالیبراسیون
python main.py --calibrate

# لیست دوربین‌های موجود
python main.py --list-cameras
```

### میانبرهای کیبورد (حالت GUI)

| کلید | عملیات |
|------|--------|
| `ESC` | خروج از برنامه |
| `C` | شروع/توقف کالیبراسیون |
| `S` | ذخیره فریم جاری |
| `F11` | تمام‌صفحه |

## کالیبراسیون

کالیبراسیون آستانه‌های تشخیص را برای چشم‌های شما بهینه می‌کند تا دقت بهتری داشته باشد:

1. کلید `C` را بزنید تا کالیبراسیون آغاز شود (یا `python main.py --calibrate` را اجرا کنید)
2. **فاز ۱ (۵ ثانیه)**: چشم‌ها را **باز** نگه دارید و به دوربین نگاه کنید
3. **فاز ۲ (۵ ثانیه)**: چشم‌ها را **بسته** نگه دارید
4. کالیبراسیون به صورت خودکار کامل می‌شود و آستانه‌های بهینه ذخیره می‌شوند

داده‌های کالیبراسیون در `~/.config/eye_detector/calibration.json` ذخیره می‌شوند.

## تنظیمات

تنظیمات در `~/.config/eye_detector/config.json` ذخیره می‌شوند:

- ایندکس دستگاه دوربین، رزولوشن، FPS
- آستانه‌های تشخیص (EAR بسته/باز)
- اندازه پنجره هم‌سازی
- حساسیت تشخیص چشمک
- گزینه‌های نمایش UI

## ساختار پروژه

```
eye_detector/
├── main.py              # نقطه ورود برنامه
├── config.py            # مدیریت تنظیمات
├── eye_metrics.py       # محاسبه EAR و طبقه‌بندی چشم
├── calibration.py       # کالیبراسیون آستانه تطبیقی
├── detector.py          # ادغام MediaPipe Face Landmarker
├── ui.py                # رابط کاربری PySide6
├── download_model.py    # اسکریپت دانلود مدل
├── requirements.txt     # وابستگی‌های پایتون
├── pyproject.toml       # پیکربندی بسته‌بندی مدرن
├── README.md            # این فایل (انگلیسی)
├── README_fa.md         # این فایل (فارسی)
├── LICENSE              # مجوز MIT
├── CONTRIBUTING.md      # راهنمای مشارکت
├── CHANGELOG.md         # تاریخچه نسخه‌ها
├── CODE_OF_CONDUCT.md   # استانداردهای جامعه
├── .gitignore           # قوانین نادیده‌گیری گیت
├── TODO.md              # پیگیری توسعه
├── assets/
│   └── face_landmarker.task  # مدل MediaPipe (دانلود شده)
└── tests/
    ├── test_eye_metrics.py
    └── test_calibration.py
```

## معماری

### ماژول‌های اصلی

1. **config.py** - مدیریت متمرکز تنظیمات با پایداری JSON
2. **eye_metrics.py** - محاسبه EAR، هم‌سازی زمانی، تشخیص چشمک
3. **calibration.py** - کالیبراسیون دو فاز (چشم باز/بسته)
4. **detector.py** - پوشش MediaPipe Face Landmarker با پردازش فریم
5. **ui.py** - GUI در PySide6 با فید ویدیویی، پانل‌های وضعیت، تنظیمات

### خط لوله تشخیص

```
فریم وب‌کم → MediaPipe Face Landmarker → ۴۶۸ نشانگر چهره
    → استخراج ۶ نشانگر برای هر چشم → محاسبه EAR
    → هم‌سازی زمانی (میانگین متحرک)
    → طبقه‌سازی با هیستریز (باز/بسته/نامشخص)
    → تشخیص چشمک و ردیابی مدت بسته بودن
```

### نسبت ابعاد چشم (EAR)

```
EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

که در آن:
- p1, p4: گوشه‌های افقی چشم
- p2, p6: نشانگرهای بالایی کف چشم
- p3, p5: نشانگرهای پایینی کف چشم
```

## تست

اجرای تست‌های واحد:
```bash
python -m pytest tests/ -v
```

اجرای تست با پوشش کد:
```bash
python -m pytest tests/ --cov=. --cov-report=html
```

## بهینه‌سازی عملکرد

برای لپ‌تاپ‌های ضعیف:
- کاهش رزولوشن دوربین در تنظیمات (پیش‌فرض ۶۴۰x۴۸۰)
- کاهش پنجره هم‌سازی (پیش‌فرض: ۵ فریم)
- غیرفعال کردن پوشش مش چهره در تنظیمات
- بستن سایر برنامه‌ها

معمولاً استفاده از CPU: ۱۵-۳۰٪ در لپ‌تاپ‌های مدرن، ۳۰-۵۰٪ در سخت‌افزارهای قدیمی.

## عیب‌یابی

### دوربین شناسایی نمی‌شود
```bash
# لیست دستگاه‌های ویدیویی
ls /dev/video*

# بررسی مجوزهای دوربین
sudo usermod -a -G video $USER
# خروج و مجدداً ورود کنید
```

### نرخ تشخیص پایین
- اطمینان از روشنایی خوب روی چهره
- قرار دادن چهره در مرکز فریم
- اجرای کالیبراسیون (کلید `C`)
- تنظیم حساسیت در پانل تنظیمات

### مدل پیدا نشد
```bash
# دانلود مجدد مدل
rm assets/face_landmarker.task
wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -O assets/face_landmarker.task
```

### مشکلات GUI در Wayland
```bash
# اجبار به بک‌اند X11
QT_QPA_PLATFORM=xcb python main.py
```

### هشدارهای MediaPipe
لاگ‌های اولیه MediaPipe (INFO/WARN درباره XNNPACK، EGL و...) طبيعي هستند و می‌توان با تنظیم متغیر محیطی زیر آن‌ها را غیرفعال کرد:
```bash
export ABSL_MIN_LOG_LEVEL=2  # غیرفعال کردن INFO/WARN
python main.py
```

## مشارکت

1. مخزن را Fork کنید
2. یک شاخه ویژگی بسازید (`git checkout -b feature/amazing-feature`)
6. تغییرات را Commit کنید (`git commit -m 'Add amazing feature'`)
7. به شاخه Push کنید (`git push origin feature/amazing-feature`)
8. یک Pull Request باز کنید

## مجوز

این پروژه تحت مجوز MIT منتشر شده است - برای جزئیات فایل [LICENSE](LICENSE) را ببینید.

## تشکر

- [MediaPipe](https://mediapipe.dev/) برای تشخیص نشانگر چهره
- [OpenCV](https://opencv.org/) برای پردازش تصویر
- [PySide6](https://wiki.qt.io/Qt_for_Python) برای فریم‌ورک GUI
- [NumPy](https://numpy.org/) برای محاسبات عددی

## استشهاد

اگر از این پروژه در پژوهش استفاده می‌کنید، لطفاً استشهاد کنید:

```bibtex
@software{eye_detector,
  title = {Eye Detector: Real-time Eye State Detection},
  author = {Eye Detector Contributors},
  year = {2024},
  url = {https://github.com/yo-meiti/eye-detector}
}
```