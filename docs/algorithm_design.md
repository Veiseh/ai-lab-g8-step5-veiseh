# طراحی الگوریتم اصلی — شبه‌کد و تقسیم ماژولار

این سند بخش **طراحی** گام پنجم را پوشش می‌دهد: انتخاب الگوریتم اصلی، تقسیم آن به ماژول‌های مستقل، شبه‌کد دقیق هر مرحله و تحلیل پیچیدگی زمانی و فضایی.

## ۱. انتخاب الگوریتم اصلی و دلیل ارتقا از گام چهارم

در گام چهارم، مدل‌های پایه (`Nearest Centroid`، `k-NN` و `Gaussian Naive Bayes`) روی ۲۸ ویژگی صوتی ارزیابی شدند و بهترین مدل سطح قطعه به ۷۱٫۴۳٪ دقت و ۶۱٫۱۱٪ Macro-F1 در LOOCV رسید. سه ضعف کلیدی در گام چهارم شناسایی شد:

1. **مرز تصمیم خطی یا محلی:** `Nearest Centroid` هر ژانر را فقط با یک مرکز خلاصه می‌کند و هم‌پوشانی غیرخطی `blues ↔ rock` را تفکیک نمی‌کند.
2. **فرض استقلال ویژگی‌ها:** `Gaussian NB` همبستگی بین ضرایب MFCC و ویژگی‌های طیفی را نادیده می‌گیرد.
3. **حساسیت به عدم‌توازن ۵ به ۱:** مدل‌های فاصله‌ای پایه وزن یکسانی به کلاس‌های کم‌نمونه و پرنمونه می‌دهند.

برای رفع این موارد، الگوریتم اصلی پروژه **ماشین بردار پشتیبان چندکلاسه با کرنل گوسی RBF و حل‌کننده SMO (One-vs-Rest RBF Kernel SVM + PCA)** همراه با **استخراج ۷۴ ویژگی صوتی پیشرفته** و **تجمیع احتمالاتی برش‌های ۳ ثانیه‌ای** انتخاب شد:

- **کرنل RBF** مرزهای تصمیم غیرخطی بین ژانرها می‌سازد.
- **حاشیه بیشینه + وزن‌دهی متوازن کلاس‌ها ($C_+$, $C_-$)** اثر عدم‌توازن داده را کنترل می‌کند.
- **نگاشت PCA مبتنی بر SVD (فقط روی داده آموزش)** همبستگی بین ۷۴ ویژگی را حذف می‌کند و فاصله اقلیدسی درون کرنل RBF را پایدار می‌سازد.
- **تجمیع احتمالاتی در سطح قطعه** نویز برش‌های ۳ ثانیه‌ای را کاهش می‌دهد.

## ۲. تقسیم الگوریتم (Architecture & Decomposition)

الگوریتم به ۶ ماژول مستقل با مسئولیت مشخص تقسیم شده است:

```mermaid
flowchart LR
    A["1. Audio Framing\n(WAV 22.05kHz -> 30s / 3s)"] --> B["2. Acoustic Extractor\n(74 Features: Time, STFT,\nMFCC, Delta, Contrast, Chroma)"]
    B --> C["3. Preprocessing\n(Train-only Z-Score + SVD PCA 95%)"]
    C --> D["4. RBF Kernel\n(K = exp(-gamma ||x-z||^2))"]
    D --> E["5. Binary SMO Solver\n(Class-balanced Dual QP)"]
    E --> F["6. OvR Multi-Class\n& Track Probability Aggregation"]
```

| ماژول | فایل و کلاس در کد | ورودی | خروجی |
|---|---|---|---|
| ۱. بارگذاری و برش صوت | [`src/prepare_data.py`](../src/prepare_data.py) (`load_wav_mono`) | فایل WAV خام | سیگنال مونو نرمال‌شده در `[-1, 1]` و ۱۰ برش ۳ ثانیه‌ای |
| ۲. استخراج ویژگی پیشرفته | [`src/prepare_data.py`](../src/prepare_data.py) (`extract_enhanced_features`) | سیگنال صوتی و نرخ نمونه‌برداری | بردار ۷۴ ویژگی (۲۸ پایه + ۱۳ انحراف MFCC + ۱۳ Delta-MFCC + ۲ Flux + ۶ Contrast + ۱۲ Chroma) |
| ۳. پیش‌پردازش بدون نشت | [`src/algorithm/preprocessing.py`](../src/algorithm/preprocessing.py) (`FeaturePipeline`) | ماتریس ویژگی آموزش/آزمون | بردارهای استانداردشده و نگاشت‌شده با SVD-PCA (۹۵٪ واریانس) |
| ۴. کرنل گوسی RBF | [`src/algorithm/kernel_svm.py`](../src/algorithm/kernel_svm.py) (`rbf_kernel`) | دو ماتریس ویژگی $X, Y$ و $\gamma$ | ماتریس گرام متقارن و نیمه‌معین مثبت $K(X, Y)$ |
| ۵. حل‌کننده دوتایی SMO | [`src/algorithm/kernel_svm.py`](../src/algorithm/kernel_svm.py) (`BinaryRBFSVM`) | ویژگی‌های آموزش و برچسب $\{-1, +1\}$ | بردارهای پشتیبان، ضرایب لاگرانژ $\alpha_i$ و بایاس $b$ |
| ۶. چندکلاسه OvR و تجمیع | [`src/algorithm/kernel_svm.py`](../src/algorithm/kernel_svm.py) (`OvRKernelSVM`) | برش‌ها یا قطعات آزمون | امتیاز حاشیه، احتمال هر ژانر و پیش‌بینی نهایی قطعه |

## ۳. شبه‌کد الگوریتم اصلی

### شبه‌کد ۱: استخراج ۷۴ ویژگی صوتی (مرحله حسگر)

```text
ALGORITHM ExtractEnhancedFeatures(signal, sample_rate):
    frames <- SliceWithHannWindow(signal, frame_size=2048, hop=512)
    zcr, rms <- ComputeTimeDomainStats(frames)
    mag, power, freqs <- RealFFT(frames)

    // ویژگی‌های طیفی و زیرباندها
    centroid, bandwidth, rolloff, flatness <- SpectralStats(mag, power, freqs)
    low_r, mid_r, high_r <- SubBandEnergyRatios(power, freqs, cuts=[500, 2500])

    // MFCC و پویایی زمانی
    mel_energy <- power * MelFilterbank(sample_rate, n_mels=26)^T
    mfccs <- DCT_II(log(mel_energy + eps), n_mfcc=13)
    mfcc_mean <- Mean(mfccs, axis=time)
    mfcc_std  <- Std(mfccs, axis=time)
    delta_mfcc_absmean <- Mean(|mfccs[t+1] - mfccs[t]|, axis=time)

    // ویژگی‌های ریتمیک، کنتراست و هارمونیک
    flux_mean, flux_std <- HalfWaveRectifiedSpectralFlux(Normalize(mag))
    contrast[1..6] <- OctavePeakToValleyLogRatio(mag, freqs, quantile=0.20)
    chroma[0..11]  <- Mean(Normalize(power * PitchClassBank(freqs)^T), axis=time)

    RETURN Concatenate(zcr, rms, spectral_stats, sub_bands,
                       mfcc_mean, mfcc_std, delta_mfcc_absmean,
                       flux, contrast, chroma)   // بردار ۷۴بعدی
```

### شبه‌کد ۲: پیش‌پردازش بدون نشت (Z-Score + SVD PCA)

```text
ALGORITHM FitFeaturePipeline(X_train, variance_ratio=0.95):
    mu <- Mean(X_train, axis=0)
    sigma <- Std(X_train, axis=0); replace values < 1e-8 with 1.0
    Z_train <- (X_train - mu) / sigma

    // تجزیه مقدار تکین فقط روی داده آموزش
    U, S, V^T <- SVD(Z_train - Mean(Z_train))
    explained <- S^2 / Sum(S^2)
    k <- smallest index such that CumSum(explained)[k] >= variance_ratio
    P_k <- V^T[0:k]

    RETURN (mu, sigma, Mean(Z_train), P_k)

ALGORITHM TransformFeaturePipeline(X, params):
    Z <- (X - params.mu) / params.sigma
    RETURN (Z - params.z_mean) * params.P_k^T
```

### شبه‌کد ۳: آموزش SVM دوتایی با کرنل RBF و الگوریتم SMO

مسئله بهینه‌سازی دوگان با حاشیه نرم و جریمه متوازن کلاس‌ها:

$$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j K(x_i, x_j)$$

$$\text{subject to } 0 \le \alpha_i \le C_i, \quad \sum_{i=1}^{n} \alpha_i y_i = 0, \quad C_i = \begin{cases} C \cdot \frac{n}{2 n_+} & y_i = +1 \\ C \cdot \frac{n}{2 n_-} & y_i = -1 \end{cases}$$

```text
ALGORITHM TrainBinaryRBFSVM(X, y in {-1, +1}, C, gamma, tol, max_passes):
    IF gamma == "scale":
        gamma <- 1 / (num_features(X) * Var(X))

    C_vec[i] <- BalancedClassWeight(y[i], C)
    K <- RBFKernelMatrix(X, X, gamma)   // K[i, j] = exp(-gamma * ||x_i - x_j||^2)

    alpha <- zeros(n);  b <- 0;  f <- zeros(n);  E <- -y
    passes <- 0

    WHILE passes < max_passes AND iters < max_iter:
        num_changed <- 0
        FOR i = 0 .. n-1:
            r_i <- E[i] * y[i]
            IF (r_i < -tol AND alpha[i] < C_vec[i]) OR (r_i > tol AND alpha[i] > 0):
                // انتخاب قطعی جفت دوم با بیشترین اختلاف خطا |E[i] - E[j]|
                j <- ArgMax_{j != i} |E[i] - E[j]|

                Compute box bounds [L, H] for alpha[j] preserving alpha_i*y_i + alpha_j*y_j = const
                eta <- 2 * K[i, j] - K[i, i] - K[j, j]
                IF L < H AND eta < 0:
                    alpha_j_new <- Clip(alpha[j] - y[j] * (E[i] - E[j]) / eta, L, H)
                    IF |alpha_j_new - alpha[j]| > eps:
                        alpha_i_new <- alpha[i] + y[i] * y[j] * (alpha[j] - alpha_j_new)
                        Update bias b using KKT free-variable rule (b1, b2, or midpoint)
                        Update cached f and E in O(n) using K[i, :] and K[j, :]
                        num_changed <- num_changed + 1
        passes <- (passes + 1) IF num_changed == 0 ELSE 0

    SV <- { i : alpha[i] > 1e-6 }
    RETURN (X[SV], y[SV], alpha[SV], b, gamma)
```

### شبه‌کد ۴: طبقه‌بندی چندکلاسه OvR و تجمیع برش‌های صوتی

```text
ALGORITHM PredictOvRTrack(segments_of_track, pipeline, models, classes):
    Z <- TransformFeaturePipeline(segments_of_track, pipeline)
    FOR each segment z in Z:
        FOR each class c in classes:
            score[c] <- Sum_{s in SV_c} alpha_s * y_s * exp(-gamma_c * ||z - x_s||^2) + b_c
        prob[z] <- Softmax(score / temperature)

    mean_prob <- Mean(prob, axis=segments)
    predicted_genre <- classes[ArgMax(mean_prob)]
    RETURN predicted_genre, mean_prob
```

## ۴. تحلیل پیچیدگی زمانی و فضایی

فرض کنید $n$ تعداد نمونه‌های آموزش، $d$ تعداد ویژگی‌ها ($d=74$)، $k$ ابعاد پس از PCA ($k \le \min(n, d)$)، $M$ تعداد ژانرها و $n_{\text{SV}}$ میانگین تعداد بردارهای پشتیبان باشد:

| مرحله | پیچیدگی زمانی | پیچیدگی فضایی |
|---|---|---|
| پیش‌پردازش Z-Score + SVD PCA | $O(n \cdot d \cdot \min(n, d))$ | $O(n \cdot d)$ |
| ساخت ماتریس کرنل RBF | $O(n^2 \cdot k)$ | $O(n^2)$ |
| آموزش $M$ مدل دوتایی SMO | $O(M \cdot T \cdot n)$ (با به‌روزرسانی افزایشی $O(n)$ در هر گام) | $O(n^2 + M \cdot n_{\text{SV}} \cdot k)$ |
| استنتاج برای هر نمونه جدید | $O(M \cdot n_{\text{SV}} \cdot k)$ | $O(M \cdot n_{\text{SV}})$ |

در آزمایش عملی روی ۱۰۰ برش آموزش و ۴۰ برش آزمون، کل زمان آموزش مدل چندکلاسه حدود **۳۲۵ میلی‌ثانیه** و زمان استنتاج هر برش صوتی حدود **۰٫۰۰۴ میلی‌ثانیه** اندازه‌گیری شده است.
