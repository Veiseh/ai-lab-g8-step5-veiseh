# گام پنجم آزمایشگاه هوش مصنوعی — الگوریتم اصلی (OvR RBF Kernel SVM)

- **گروه:** ۶
- **موضوع پروژه:** تشخیص ژانر موسیقی (Music Genre Classification)
- **گام:** پنجم — الگوریتم اصلی (تحویل جلسه ۸)
- **پوشش این مخزن:** طراحی شبه‌کد و تقسیم ماژولار الگوریتم، پیاده‌سازی کامل الگوریتم اصلی از صفر با NumPy، آماده‌سازی ورودی و آزمون‌های واحد، و گزارش مقایسه با مدل پایه گام چهارم

این مخزن نسخه کامل و مستقل گام پنجم است که مستقیماً بر پایه نتایج و محدودیت‌های گام چهارم ساخته شده است و **الگوریتم اصلی (`One-vs-Rest RBF Kernel SVM` با حل‌کننده قطعی SMO + `SVD-PCA` + استخراج ۷۴ ویژگی صوتی پیشرفته)** را در برابر مدل‌های پایه گام چهارم روی داده‌های واقعی گروه می‌سنجد.

## مخزن‌های مرتبط

| بخش | مخزن |
|---|---|
| گام اول — تعریف مسئله و PEAS | [Ho3einWave/ai-lab-g3-step1-baseri](https://github.com/Ho3einWave/ai-lab-g3-step1-baseri) |
| گام دوم — منبع و ساختار داده | [Ho3einWave/ai-lab-g4-step2-baseri](https://github.com/Ho3einWave/ai-lab-g4-step2-baseri) |
| گام سوم — کد و داده صوتی گروه | [Veiseh/ai-lab-g5-step3-veiseh](https://github.com/Veiseh/ai-lab-g5-step3-veiseh) |
| گام سوم — مستندات EDA | [Ho3einWave/ai-lab-g5-step3-baseri](https://github.com/Ho3einWave/ai-lab-g5-step3-baseri) |
| گام چهارم — مدل پایه (Baseline) | [Ho3einWave/ai-lab-g7-step4-baseri](https://github.com/Ho3einWave/ai-lab-g7-step4-baseri) |
| گام پنجم — الگوریتم اصلی (همین مخزن) | [Ho3einWave/ai-lab-g8-step5-baseri](https://github.com/Ho3einWave/ai-lab-g8-step5-baseri) |

## خلاصه نتایج: گام ۴ (پایه) در برابر گام ۵ (الگوریتم اصلی)

| پروتکل ارزیابی بدون نشت | بهترین مدل پایه گام ۴ | الگوریتم اصلی گام ۵ (`OvR RBF-SVM + PCA-95%`) | میزان بهبود |
|---|---|---|---|
| **LOOCV روی ۱۴ قطعه (۵ ژانر)** | ۷۱٫۴۳٪ Acc / ۶۱٫۱۱٪ F1 (۱۰/۱۴) | **۸۵٫۷۱٪ Acc / ۷۰٫۴۸٪ F1 (۱۲/۱۴)** | **+۱۴٫۲۸٪ Acc / +۹٫۳۷٪ F1** |
| **LOOCV روی ۱۳ قطعه (۴ ژانر بدون `jazz`)** | ۷۶٫۹۲٪ Acc / ۷۸٫۱۷٪ F1 (۱۰/۱۳) | **۹۲٫۳۱٪ Acc / ۹۱٫۴۳٪ F1 (۱۲/۱۳)** | **+۱۵٫۳۹٪ Acc / +۱۳٫۲۶٪ F1** |
| **LOTO ۱۴ مرحله‌ای — سطح برش (۱۴۰ برش)** | ۷۲٫۱۴٪ Acc / ۵۹٫۵۶٪ F1 | **۷۵٫۷۱٪ Acc / ۶۲٫۵۹٪ F1** | **+۳٫۵۷٪ Acc / +۳٫۰۳٪ F1** |
| **LOTO ۱۴ مرحله‌ای — تجمیع قطعه (۱۴ قطعه)** | ۷۸٫۵۷٪ Acc / ۶۴٫۸۵٪ F1 (۱۱/۱۴) | **۸۵٫۷۱٪ Acc / ۷۰٫۴۸٪ F1 (۱۲/۱۴)** | **+۷٫۱۴٪ Acc / +۵٫۶۳٪ F1** |
| **LOTO ۱۳ مرحله‌ای — تجمیع قطعه (بدون `jazz`)** | ۷۶٫۹۲٪ Acc / ۷۸٫۱۷٪ F1 (۱۰/۱۳) | **۹۲٫۳۱٪ Acc / ۹۱٫۴۳٪ F1 (۱۲/۱۳)** | **+۱۵٫۳۹٪ Acc / +۱۳٫۲۶٪ F1** |

![مقایسه مدل‌های پایه گام ۴ با الگوریتم اصلی گام ۵](reports/plots/step4_vs_step5_comparison.png)

## ویژگی‌های کلیدی الگوریتم اصلی

1. **استخراج ۷۴ ویژگی صوتی بدون وابستگی سنگین:** ارتقای ۲۸ ویژگی گام چهارم با افزودن انحراف معیار MFCCها، Delta-MFCC، Spectral Flux، Spectral Contrast در ۶ باند اکتاو و پروفایل هارمونیک ۱۲-باند Chroma (تنها با `wave` و `numpy`).
2. **پیش‌پردازش بدون نشت:** نرمال‌سازی Z-Score و کاهش ابعاد دقیق SVD-PCA (حفظ ۹۵٪ واریانس) صرفاً روی داده آموزش هر مرحله.
3. **حل‌کننده قطعی SMO برای کرنل RBF:** پیاده‌سازی شفاف و از صفر بهینه‌سازی دوگان SVM با حاشیه نرم و **جریمه متوازن کلاس‌ها ($C_+$, $C_-$)** برای مقابله با عدم‌توازن ۵ به ۱ داده‌ها.
4. **تجمیع احتمالاتی برش‌های ۳ ثانیه‌ای:** محاسبه احتمالات هر برش و میانگین‌گیری در سطح قطعه، که دو خطای گام چهارم (`hiphop.00013.wav` و `rock.00001.wav`) را به‌طور کامل برطرف کرد.
5. **تست‌پذیری و بازتولید:** ۷ آزمون واحد خودکار برای بررسی تقارن/PSD کرنل، ارضای قیود دوگان SMO، حل مسئله غیرخطی XOR، عدم نشت داده و صحت ویژگی‌ها.

## مستندات و گزارش‌ها

| فایل | توضیح |
|---|---|
| [`docs/algorithm_design.md`](docs/algorithm_design.md) | **طراحی:** نمودار معماری، تقسیم ۶ ماژول، شبه‌کد کامل هر مرحله و تحلیل پیچیدگی |
| [`docs/algorithm_report.md`](docs/algorithm_report.md) | **مستندات و ارزیابی:** نتایج کامل، مقایسه گام ۴ و ۵، ماتریس‌های درهم‌ریختگی، تحلیل خطا و حساسیت پارامتر $C$ |
| [`reports/main_algorithm_results.json`](reports/main_algorithm_results.json) | خروجی ماشینی کامل همه پروتکل‌ها و منحنی حساسیت |
| [`reports/loto_track_predictions.csv`](reports/loto_track_predictions.csv) | پیش‌بینی تک‌تک قطعات در اعتبارسنجی ۱۴ مرحله‌ای LOTO |
| [`reports/plots/`](reports/plots) | چهار نمودار مقایسه، ماتریس درهم‌ریختگی برش/قطعه و حساسیت پارامتر $C$ |

## چک‌لیست گام پنجم

- [x] **طراحی:** شبه‌کد دقیق و تقسیم الگوریتم به ۶ ماژول مستقل ([`docs/algorithm_design.md`](docs/algorithm_design.md))
- [x] **کد:** پیاده‌سازی ماژولار الگوریتم اصلی (`src/algorithm/preprocessing.py`، `src/algorithm/kernel_svm.py`، `src/algorithm/metrics.py`)
- [x] **داده و ارزیابی:** آماده‌سازی ورودی ۷۴ ویژگی (`src/prepare_data.py`)، ۷ آزمون واحد (`tests/test_algorithm.py`) و بنچمارک بدون نشت (`src/run_experiment.py`)
- [x] **مستندات:** توضیح کامل الگوریتم، تحلیل نتایج، حساسیت ابرپارامتر و محدودیت‌ها ([`docs/algorithm_report.md`](docs/algorithm_report.md))

## ساختار مخزن

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── processed/
│       ├── metadata.csv                 فهرست ۱۴ قطعه با مسیر نسبی
│       ├── train.csv                    تقسیم رسمی آموزش گام دوم (۱۰ قطعه)
│       ├── test.csv                     تقسیم رسمی آزمون گام دوم (۴ قطعه)
│       ├── features_30s.csv             جدول ۷۴ ویژگی برای ۱۴ قطعه ۳۰ ثانیه‌ای
│       └── features_3s.csv              جدول ۷۴ ویژگی برای ۱۴۰ برش ۳ ثانیه‌ای
├── docs/
│   ├── algorithm_design.md              طراحی ماژولار، شبه‌کد و پیچیدگی الگوریتم
│   └── algorithm_report.md              گزارش نتایج، مقایسه با گام ۴ و تحلیل خطا
├── src/
│   ├── prepare_data.py                  آماده‌سازی ورودی و استخراج ۷۴ ویژگی صوتی
│   ├── run_experiment.py                اجرای بنچمارک بدون نشت و تولید نمودارها
│   └── algorithm/
│       ├── __init__.py
│       ├── preprocessing.py             StandardScaler و SVD PCAProjector بدون نشت
│       ├── kernel_svm.py                کرنل RBF، حل‌کننده SMO و OvRKernelSVM
│       └── metrics.py                   معیارها و مدل‌های مرجع گام ۴ برای مقایسه
├── tests/
│   └── test_algorithm.py                ۷ آزمون واحد و ویژگی ریاضی الگوریتم
└── reports/
    ├── main_algorithm_results.json
    ├── loto_track_predictions.csv
    ├── loto_segment_predictions.csv
    └── plots/
        ├── step4_vs_step5_comparison.png
        ├── confusion_matrix_loto_segments.png
        ├── confusion_matrix_loto_tracks.png
        └── hyperparameter_sensitivity.png
```

## اجرا و بازتولید

### ۱. اجرای آزمون‌های واحد و بنچمارک کامل (روی ویژگی‌های آماده)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 src/run_experiment.py
```

### ۲. استخراج مجدد ۷۴ ویژگی از فایل‌های WAV خام گروه

```bash
python3 src/prepare_data.py \
  --audio-root ../ai-lab-g5-step3-veiseh/data/genres_original
python3 src/run_experiment.py
```
