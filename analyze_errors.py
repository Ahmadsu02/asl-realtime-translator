import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
import os

MODEL_DIR = 'trained_models_ensemble'
PROCESSED_DIR = 'processed_data'

# مسارات النماذج بالترتيب — يختار أول موجود
MODEL_PATHS = [
    'trained_models_ensemble/model_gru/model.keras',
    'trained_models_ensemble/model_bigru/model.keras',
    'trained_models_ensemble/model_lstm/model.keras',
    'trained_models_ensemble/model_cnn_lstm/model.keras',
]
METADATA_PATH = 'trained_models_ensemble/ensemble_metadata.pkl'


def load_data():
    """تحميل البيانات"""
    data_path = os.path.join(PROCESSED_DIR, 'dataset_motion_features.pkl')

    if not os.path.exists(data_path):
        data_path = os.path.join(PROCESSED_DIR, 'dataset_two_hands.pkl')

    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    return data['sequences'], data['labels'], data['gesture_names']


def load_model_and_metadata():
    """تحميل النموذج والـ metadata"""
    # البحث عن أول نموذج موجود
    model_path = None
    for path in MODEL_PATHS:
        if os.path.exists(path):
            model_path = path
            break

    if model_path is None:
        raise FileNotFoundError(
            f'No model found! Searched in:\n' +
            '\n'.join(f'  - {p}' for p in MODEL_PATHS)
        )

    print(f'Loading model: {model_path}')
    model = keras.models.load_model(model_path)

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(f'Metadata not found: {METADATA_PATH}')

    with open(METADATA_PATH, 'rb') as f:
        metadata = pickle.load(f)

    return model, metadata


def analyze_confusion_matrix(y_true, y_pred, gesture_names):
    """تحليل مفصل للـ confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    print('\n' + '=' * 70)
    print('📊 CONFUSION MATRIX ANALYSIS')
    print('=' * 70)

    # رسم confusion matrix محسّن
    plt.figure(figsize=(14, 12))

    # حساب النسب المئوية
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    # رسم
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='RdYlGn',
                xticklabels=gesture_names, yticklabels=gesture_names,
                cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)

    plt.title('Confusion Matrix (Percentage)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    save_path = os.path.join(MODEL_DIR, 'confusion_matrix_detailed.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\n✓ Detailed confusion matrix saved: {save_path}')
    plt.close()

    # تحليل الأخطاء
    print('\n🔍 ERROR ANALYSIS:')
    print('-' * 70)

    errors = []

    for i, true_gesture in enumerate(gesture_names):
        for j, pred_gesture in enumerate(gesture_names):
            if i != j and cm[i, j] > 0:
                error_rate = cm_percent[i, j]
                if error_rate > 5:  # أخطاء أكبر من 5%
                    errors.append({
                        'true': true_gesture,
                        'predicted': pred_gesture,
                        'count': cm[i, j],
                        'rate': error_rate
                    })

    # ترتيب حسب نسبة الخطأ
    errors = sorted(errors, key=lambda x: x['rate'], reverse=True)

    if len(errors) > 0:
        print('\n⚠️  TOP CONFUSION PAIRS (Error > 5%):')
        print(f"{'True Gesture':<15} {'→':<3} {'Predicted As':<15} {'Count':<8} {'Rate':<8}")
        print('-' * 70)

        for error in errors[:10]:  # أعلى 10 أخطاء
            print(f"{error['true']:<15} {'→':<3} {error['predicted']:<15} "
                  f"{error['count']:<8} {error['rate']:>6.1f}%")
    else:
        print('\n✓ No major confusion pairs found (all < 5%)')

    return errors


def analyze_per_class_performance(y_true, y_pred, gesture_names):
    """تحليل الأداء لكل gesture"""
    print('\n' + '=' * 70)
    print('📈 PER-CLASS PERFORMANCE ANALYSIS')
    print('=' * 70)

    cm = confusion_matrix(y_true, y_pred)

    # حساب metrics لكل class
    metrics = []

    for i, gesture in enumerate(gesture_names):
        tp = cm[i, i]  # True Positives
        fp = cm[:, i].sum() - tp  # False Positives
        fn = cm[i, :].sum() - tp  # False Negatives
        tn = cm.sum() - tp - fp - fn  # True Negatives

        # حساب Precision, Recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        total_samples = cm[i, :].sum()

        metrics.append({
            'gesture': gesture,
            'samples': total_samples,
            'correct': tp,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': tp / total_samples if total_samples > 0 else 0
        })

    # ترتيب حسب F1 score (من الأسوأ للأحسن)
    metrics_sorted = sorted(metrics, key=lambda x: x['f1'])

    print(
        f"\n{'Gesture':<15} {'Samples':<8} {'Correct':<8} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Accuracy':<10}")
    print('-' * 70)

    weak_gestures = []

    for m in metrics_sorted:
        status = '⚠️' if m['f1'] < 0.85 else '✓'
        print(f"{status} {m['gesture']:<13} {m['samples']:<8} {m['correct']:<8} "
              f"{m['precision']:<10.3f} {m['recall']:<10.3f} {m['f1']:<10.3f} {m['accuracy']:<10.3f}")

        if m['f1'] < 0.85:
            weak_gestures.append(m)

    # رسم bar chart
    plt.figure(figsize=(14, 6))

    gestures = [m['gesture'] for m in metrics]
    f1_scores = [m['f1'] for m in metrics]
    colors = ['#ff4444' if f1 < 0.85 else '#00ff00' for f1 in f1_scores]

    plt.bar(gestures, f1_scores, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=0.85, color='red', linestyle='--', label='Target: 85%')
    plt.axhline(y=np.mean(f1_scores), color='blue', linestyle='--',
                label=f'Average: {np.mean(f1_scores):.1%}')

    plt.title('F1 Score per Gesture', fontsize=16, fontweight='bold')
    plt.xlabel('Gesture', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(MODEL_DIR, 'per_class_performance.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\n✓ Per-class performance chart saved: {save_path}')
    plt.close()

    return weak_gestures


def analyze_confidence_distribution(model, X_test, y_test, gesture_names):
    """تحليل توزيع الثقة"""
    print('\n' + '=' * 70)
    print('🎯 CONFIDENCE DISTRIBUTION ANALYSIS')
    print('=' * 70)

    predictions = model.predict(X_test, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    max_confidences = np.max(predictions, axis=1)

    correct = predicted_classes == y_test

    # ثقة التنبؤات الصحيحة vs الخاطئة
    correct_confidences = max_confidences[correct]
    wrong_confidences = max_confidences[~correct]

    print(f'\n📊 Confidence Statistics:')
    print(f'  Correct predictions: {len(correct_confidences)} samples')
    print(f'    - Mean confidence: {correct_confidences.mean():.3f}')
    print(f'    - Median confidence: {np.median(correct_confidences):.3f}')
    print(f'    - Min confidence: {correct_confidences.min():.3f}')

    print(f'\n  Wrong predictions: {len(wrong_confidences)} samples')
    if len(wrong_confidences) > 0:
        print(f'    - Mean confidence: {wrong_confidences.mean():.3f}')
        print(f'    - Median confidence: {np.median(wrong_confidences):.3f}')
        print(f'    - Max confidence: {wrong_confidences.max():.3f}')

    # رسم
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(correct_confidences, bins=30, alpha=0.7, color='green',
                 label=f'Correct ({len(correct_confidences)})', edgecolor='black')
    if len(wrong_confidences) > 0:
        axes[0].hist(wrong_confidences, bins=30, alpha=0.7, color='red',
                     label=f'Wrong ({len(wrong_confidences)})', edgecolor='black')

    axes[0].axvline(0.7, color='blue', linestyle='--', label='Threshold: 0.7')
    axes[0].set_xlabel('Confidence', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Box plot
    data_to_plot = [correct_confidences]
    labels = ['Correct']
    if len(wrong_confidences) > 0:
        data_to_plot.append(wrong_confidences)
        labels.append('Wrong')

    bp = axes[1].boxplot(data_to_plot, labels=labels, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightgreen')
    if len(wrong_confidences) > 0:
        bp['boxes'][1].set_facecolor('lightcoral')

    axes[1].axhline(0.7, color='blue', linestyle='--', label='Threshold: 0.7')
    axes[1].set_ylabel('Confidence', fontsize=12)
    axes[1].set_title('Confidence Box Plot', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(MODEL_DIR, 'confidence_analysis.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'\n✓ Confidence analysis saved: {save_path}')
    plt.close()

    # التنبؤات الخاطئة بثقة عالية
    high_conf_wrong = max_confidences[~correct] > 0.8
    if high_conf_wrong.sum() > 0:
        print(f'\n⚠️  WARNING: {high_conf_wrong.sum()} wrong predictions with confidence > 80%')
        print('   This indicates similar gestures that need more data or better features.')


def find_problematic_samples(model, X_test, y_test, gesture_names):
    """إيجاد العينات الأكثر إشكالية"""
    print('\n' + '=' * 70)
    print('🔎 PROBLEMATIC SAMPLES ANALYSIS')
    print('=' * 70)

    predictions = model.predict(X_test, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    max_confidences = np.max(predictions, axis=1)

    # العينات الخاطئة
    wrong_indices = np.where(predicted_classes != y_test)[0]

    if len(wrong_indices) > 0:
        print(f'\n⚠️  Found {len(wrong_indices)} misclassified samples:')
        print(f"{'Index':<8} {'True':<15} {'Predicted':<15} {'Confidence':<12}")
        print('-' * 70)

        # ترتيب حسب الثقة (من الأعلى للأقل - الأخطاء الأكثر مشكلة)
        sorted_wrong = sorted(wrong_indices,
                              key=lambda i: max_confidences[i],
                              reverse=True)

        for idx in sorted_wrong[:15]:  # أعلى 15 خطأ
            true_label = gesture_names[y_test[idx]]
            pred_label = gesture_names[predicted_classes[idx]]
            confidence = max_confidences[idx]

            print(f"{idx:<8} {true_label:<15} {pred_label:<15} {confidence:<12.3f}")


def generate_recommendations(errors, weak_gestures):
    """توليد توصيات للتحسين"""
    print('\n' + '=' * 70)
    print('💡 RECOMMENDATIONS FOR IMPROVEMENT')
    print('=' * 70)

    recommendations = []

    # 1. تحليل الأخطاء الشائعة
    if len(errors) > 0:
        print('\n1️⃣  ADDRESS CONFUSION PAIRS:')
        for error in errors[:5]:
            rec = f"   • {error['true']} ↔ {error['predicted']}: Collect more diverse data"
            print(rec)
            recommendations.append(rec)

    # 2. تحسين الـ gestures الضعيفة
    if len(weak_gestures) > 0:
        print('\n2️⃣  IMPROVE WEAK GESTURES (F1 < 85%):')
        for gesture in weak_gestures:
            rec = f"   • {gesture['gesture']}: Record {20 - gesture['samples']}+ more samples"
            print(rec)
            recommendations.append(rec)

    # 3. توصيات عامة
    print('\n3️⃣  GENERAL IMPROVEMENTS:')
    general_recs = [
        "   • Increase training data to 30+ samples per gesture",
        "   • Add more lighting conditions (bright, dim, backlit)",
        "   • Vary background complexity",
        "   • Include different hand sizes and skin tones",
        "   • Record at different speeds (slow, normal, fast)",
        "   • Use stronger data augmentation",
        "   • Try attention mechanism in model",
        "   • Increase model capacity (more LSTM units)",
        "   • Train for more epochs (200+)"
    ]

    for rec in general_recs:
        print(rec)
        recommendations.append(rec)

    return recommendations


def main():
    print('\n' + '=' * 70)
    print('🔬 COMPREHENSIVE MODEL ERROR ANALYSIS')
    print('=' * 70)

    # تحميل
    sequences, labels, gesture_names = load_data()
    model, metadata = load_model_and_metadata()

    # Test split (نفس الـ split المستخدم في التدريب)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        sequences, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # التنبؤ
    predictions = model.predict(X_test, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)

    # استخراج الدقة من الـ metadata بطريقة متوافقة مع ensemble
    acc_dict = metadata.get('test_accuracies', {})
    if isinstance(acc_dict, dict) and len(acc_dict) > 0:
        best_acc = max(acc_dict.values())
    else:
        best_acc = metadata.get('test_accuracy', metadata.get('ensemble_accuracy', 0))

    print(f'\nDataset: {len(X_test)} test samples')
    print(f'Model accuracy: {best_acc:.1%}')

    # التحليلات
    errors = analyze_confusion_matrix(y_test, predicted_classes, gesture_names)
    weak_gestures = analyze_per_class_performance(y_test, predicted_classes, gesture_names)
    analyze_confidence_distribution(model, X_test, y_test, gesture_names)
    find_problematic_samples(model, X_test, y_test, gesture_names)

    # التوصيات
    recommendations = generate_recommendations(errors, weak_gestures)

    # حفظ التقرير
    report_path = os.path.join(MODEL_DIR, 'error_analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('=' * 70 + '\n')
        f.write('ERROR ANALYSIS REPORT\n')
        f.write('=' * 70 + '\n\n')

        f.write(f'Overall Accuracy: {best_acc:.1%}\n\n')

        f.write('CONFUSION PAIRS:\n')
        for error in errors[:10]:
            f.write(f"  {error['true']} → {error['predicted']}: {error['rate']:.1f}%\n")

        f.write('\n\nWEAK GESTURES:\n')
        for g in weak_gestures:
            f.write(f"  {g['gesture']}: F1={g['f1']:.3f}\n")

        f.write('\n\nRECOMMENDATIONS:\n')
        for rec in recommendations:
            f.write(rec + '\n')

    print(f'\n\n✓ Full report saved: {report_path}')

    print('\n' + '=' * 70)
    print('✅ ANALYSIS COMPLETE!')
    print('=' * 70)
    print(f'\nGenerated files:')
    print(f'  1. {MODEL_DIR}/confusion_matrix_detailed.png')
    print(f'  2. {MODEL_DIR}/per_class_performance.png')
    print(f'  3. {MODEL_DIR}/confidence_analysis.png')
    print(f'  4. {MODEL_DIR}/error_analysis_report.txt')
    print('=' * 70)


if __name__ == '__main__':
    main()