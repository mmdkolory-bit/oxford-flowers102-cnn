# طبقه‌بندی ۱۰۲ گونه گل با CNN — دیتاست Oxford Flowers 102

این مخزن یک پروژه کامل و قابل بازتولید برای طبقه‌بندی تصاویر ۱۰۲ گونه گل است. مدل اصلی با **انتقال یادگیری EfficientNetB0** آموزش داده می‌شود. برای بررسی اثر عمق شبکه نیز سه CNN سفارشی با ۲، ۳ و ۴ بلوک کانولوشنی از ابتدا آموزش داده و روی مجموعه اعتبارسنجی مقایسه می‌شوند.

## قابلیت‌ها

- دریافت خودکار دیتاست از TensorFlow Datasets با تقسیم‌بندی رسمی train، validation و test.
- آموزش دومرحله‌ای EfficientNetB0: ابتدا فریز بودن backbone و سپس fine-tuning لایه‌های انتهایی.
- افزایش داده (Data Augmentation)، Dropout، Batch Normalization، Early Stopping و کاهش خودکار نرخ یادگیری.
- مقایسه سه معماری CNN با عمق متفاوت.
- محاسبه Accuracy، Precision، Recall و F1-score در دو حالت macro و weighted.
- محاسبه و رسم نمودار MSE بر حسب epoch؛ تابع خطای اصلی آموزش categorical cross-entropy است و MSE به‌عنوان معیار مکمل ثبت می‌شود.
- ذخیره ماتریس ابهام ۱۰۲×۱۰۲ به شکل تصویر و CSV و گزارش معیارهای هر کلاس.

## مشخصات دیتاست

| بخش | تعداد تصویر |
|---|---:|
| آموزش | ۱٬۰۲۰ |
| اعتبارسنجی | ۱٬۰۲۰ |
| آزمون | ۶٬۱۴۹ |
| **مجموع** | **۸٬۱۸۹** |

دیتاست شامل ۱۰۲ کلاس است. چون فقط ۱۰ تصویر از هر کلاس در بخش آموزش وجود دارد، مدل اصلی از وزن‌های ازپیش‌آموزش‌دیده EfficientNetB0 استفاده می‌کند. مقایسه عمق CNNها با validation انجام می‌شود و test برای ارزیابی نهایی نگه داشته می‌شود.

منبع: [مستندات رسمی Oxford Flowers 102 در TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/oxford_flowers102).

## نصب و اجرا

Python نسخه 3.10 تا 3.12 پیشنهاد می‌شود.

```bash
git clone https://github.com/<YOUR-USERNAME>/oxford-flowers102-cnn.git
cd oxford-flowers102-cnn

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### ۱. آموزش مدل اصلی و ارزیابی روی test

```bash
python -m src.train
```

تنظیمات دلخواه:

```bash
python -m src.train --epochs 20 --fine-tune-epochs 10 --batch-size 16 --image-size 224
```

### ۲. بررسی اثر تعداد لایه‌های CNN

```bash
python -m src.compare_architectures
```

این دستور سه مدل با ۲، ۳ و ۴ بلوک کانولوشنی را با تنظیمات یکسان آموزش می‌دهد و معیارهای validation را در فایل CSV و نمودار مقایسه ذخیره می‌کند.

### ۳. ارزیابی مجدد مدل ذخیره‌شده

```bash
python -m src.evaluate --model results/oxford_flowers102_efficientnetb0.keras
```

## خروجی‌ها

فایل‌های زیر در پوشه `results/` تولید می‌شوند:

- `oxford_flowers102_efficientnetb0.keras`: مدل آموزش‌دیده.
- `training_history.csv`: تاریخچه معیارها در هر epoch.
- `mse_vs_epochs.png`: نمودار MSE بر حسب epoch.
- `loss_vs_epochs.png`: نمودار خطای categorical cross-entropy.
- `accuracy_vs_epochs.png`: نمودار دقت آموزش و اعتبارسنجی.
- `test_metrics.json`: مقادیر نهایی معیارها روی test.
- `test_classification_report.csv`: گزارش هر کلاس.
- `test_confusion_matrix.png` و `test_confusion_matrix.csv`: ماتریس ابهام.
- `class_names.json`: نگاشت شماره کلاس به نام گونه گل.

مقایسه معماری‌ها در `results/architecture_comparison/` ذخیره می‌شود.

**توجه:** اعداد نهایی معیارها پس از اجرای آموزش تولید می‌شوند؛ هیچ نتیجه‌ای به‌صورت ساختگی یا از پیش تعیین‌شده در پروژه قرار نگرفته است. اجرای نخست برای دریافت دیتاست و وزن‌های ImageNet به اینترنت نیاز دارد.

## منابع

1. Nilsback, M.-E. & Zisserman, A. (2008). *Automated Flower Classification over a Large Number of Classes*.
2. [TensorFlow Datasets — Oxford Flowers 102](https://www.tensorflow.org/datasets/catalog/oxford_flowers102)
3. [Keras — EfficientNet](https://keras.io/api/applications/efficientnet/)
