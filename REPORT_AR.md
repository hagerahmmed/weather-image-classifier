# تقرير مشروع: تصنيف حالة الطقس من الصور (Weather Image Classification)

## 1. الهدف
المستخدم يرفع صورة، والموديل يحدد حالة الطقس فيها من 5 كلاسات: Cloudy, Foggy, Rainy, Shine (Sunny), Sunrise.

## 2. الداتا سيت
- المصدر: نسخة من Multi-class Weather Dataset مع كلاس Foggy مضاف، من GitHub: `ShivangModi/WeatherClassIdentification`. العدد الأصلي 1500 صورة.
- التنضيف: حذف **80 صورة مكررة/شبه مكررة** (بـ perceptual hash) لمنع تسريب نفس الصورة بين train وtest. المتبقي **1420 صورة** (Cloudy 280، Foggy 289، Rainy 278، Shine 238، Sunrise 335). مفيش صور تالفة.
- التقسيم: Stratified، seed=42: train 994، validation 213، test 213.
- الكلاسات متوازنة تقريباً (الأقل Shine 238 والأكتر Sunrise 335)، ولم أستخدم class weights.

## 3. المنهجية
1. **Baseline CNN من الصفر:** 5 طبقات Conv+BatchNorm+ReLU (4 منها متبوعة بـ MaxPooling)، Global Average Pooling، Dropout، صورة 96×96، حوالي 0.31 مليون parameter. 30 epoch، Adam مع cosine decay.
2. **Transfer Learning (MobileNetV2, ImageNet):**
   - المرحلة 1: base مجمّد، تدريب الـ head فقط (8 epochs، lr=1e-3).
   - المرحلة 2: Fine-tuning لآخر 60 طبقة من الـ base (طبقات BatchNorm مجمّدة)، 10 epochs، lr من 2e-4 بـ cosine decay.
3. **Data augmentation (للتدريب فقط):** قلب أفقي، دوران ±8%، تكبير ±15%، تباين وسطوع ±20%.
4. اختيار أفضل checkpoint حسب validation accuracy. **الـ test استُخدم مرة واحدة فقط** للتقييم النهائي.

## 4. النتائج (على الـ test، 213 صورة)
| الموديل | Val | Test | Macro-F1 |
|---|---|---|---|
| Baseline CNN | 90.6% | 92.5% | 0.923 |
| MobileNetV2 مجمّد | 91.6% | 90.6% | 0.901 |
| **MobileNetV2 Fine-tuned** | 93.9% | **95.3%** | **0.952** |

الموديل النهائي: 203 صحيحة من 213 (فترة ثقة 95% تقريباً من 91.6% إلى 97.4%).

Classification report للموديل النهائي (Test):
| الكلاس | Precision | Recall | F1 |
|---|---|---|---|
| cloudy | 0.927 | 0.905 | 0.916 |
| foggy | 0.915 | 0.977 | 0.945 |
| rainy | 0.951 | 0.951 | 0.951 |
| shine | 0.971 | 0.944 | 0.958 |
| sunrise | 1.000 | 0.980 | 0.990 |

الصور: `report/confusion_matrices.png`، `report/training_curves.png`، `report/misclassified.png`، `report/gradcam.png`.

## 5. تحليل الأخطاء (10 أخطاء)
- shine ← cloudy (2)، rainy ← foggy (2)، cloudy ← foggy (2)، وأخطاء مفردة: cloudy←shine، sunrise←cloudy، cloudy←rainy، foggy←rainy.
- معظم الأخطاء بين كلاسات متجاورة بصرياً: سماء فيها شمس وغيم، أو مطر خفيف مع ضباب. بعض الصور نفسها غامضة، وتسمية الداتا (label) ممكن تكون محل نقاش (مثلاً صورة سماء زرقاء فيها سحاب مصنفة Shine والموديل قال Cloudy).
- الـ Grad-CAM بيبيّن إن الموديل بيركز غالباً على السماء ومناطق الإضاءة والضباب، مش على عناصر عشوائية، لكن ده تفسير بصري وليس إثبات.

## 6. القيود والتحذيرات (مهم)
- الـ test صغير (213)، فالفرق بين الـ Baseline (92.5%) والـ Fine-tuned (95.3%) هو حوالي 6 صور، **وفترات الثقة بتتداخل**. الموديل الأفضل على الأرجح، لكن الفرق ليس مؤكداً إحصائياً. الـ Frozen كان أقل من الـ Baseline على الـ test.
- تدريب واحد (seed واحد) وتقسيم واحد، من غير cross-validation أو تكرار.
- كلاس Foggy مضاف للداتا الأصلية، فاحتمال إنه من مصدر مختلف قليلاً (جودة/حجم صور). لم أتحقق إن الموديل مش بيعتمد على اختلافات المصدر دي بدل الطقس.
- الدقة هنا على صور من نفس توزيع الداتا. أداءه على صور موبايل عادية أو إضاءة مختلفة أو مناطق مختلفة غير مُقاس.
- الكلاسات تفترض صورة واحدة = حالة واحدة (single-label). صورة فيها مطر وشمس معاً هتتصنف لواحد منهم.
- المرجع للدقة المفروض يكون الـ test فقط، وليس الـ validation.

## 7. أفكار تطوير
Cross-validation وعدة seeds، موديلات أكبر (EfficientNet/ResNet)، multi-label، جمع صور إضافية من مصادر متنوعة، TensorFlow Lite للموبايل.
