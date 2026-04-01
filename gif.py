"""
تحويل أول فيديو لكل إشارة إلى GIF
المتطلبات: pip install imageio Pillow
"""

import cv2
import os

# ── الإعدادات ──────────────────────────────────────────────────
RAW_DIR  = 'raw_videos'
GIF_DIR  = 'gesture_gifs'
GIF_SIZE = (280, 280)   # حجم الـ GIF
FPS      = 15           # سرعة الـ GIF
DURATION = 1000 // FPS  # مدة كل فريم بالـ milliseconds

GESTURES = [
    'hello', 'thanks', 'yes', 'no', 'help', 'please', 'sorry',
    'stop', 'loveyou', 'good', 'I', 'father', 'mother',
    'want', 'what', 'cat', 'more', 'goto', 'sign', 'done'
]


def get_first_video(gesture):
    """اختيار أول فيديو للإشارة"""
    gesture_path = os.path.join(RAW_DIR, gesture)

    if not os.path.exists(gesture_path):
        return None

    video_files = sorted([f for f in os.listdir(gesture_path)
                          if f.endswith('.mp4')])

    if not video_files:
        return None

    return os.path.join(gesture_path, video_files[0])


def video_to_gif(video_path, output_path):
    """
    تحويل فيديو لـ GIF
    - يقرأ الفريمات من الفيديو
    - يضغطهم لحجم موحد
    - يحفظهم كـ GIF
    """
    try:
        from PIL import Image
    except ImportError:
        print("❌ مكتبة Pillow مش مثبتة!")
        print("   شغّل: pip install Pillow")
        return False

    cap    = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # تحويل من BGR لـ RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # تصغير الفريم
        img = Image.fromarray(frame_rgb)
        img = img.resize(GIF_SIZE, Image.LANCZOS)
        frames.append(img)

    cap.release()

    if not frames:
        return False

    # حفظ كـ GIF
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=DURATION,
        loop=0,          # 0 = تكرار لانهائي
        optimize=True
    )

    return True


def main():
    print('\n' + '=' * 50)
    print('🎬 تحويل الفيديوهات إلى GIF')
    print('=' * 50 + '\n')

    # التحقق من وجود مكتبة Pillow
    try:
        from PIL import Image
    except ImportError:
        print("❌ مكتبة Pillow مش مثبتة!")
        print("   شغّل: pip install Pillow")
        return

    # إنشاء مجلد الـ GIFs
    os.makedirs(GIF_DIR, exist_ok=True)

    success_count = 0
    skip_count    = 0

    for gesture in GESTURES:
        video_path = get_first_video(gesture)

        if video_path is None:
            print(f'  ⚠️  تجاهل {gesture:<12} — ما في فيديوهات')
            skip_count += 1
            continue

        output_path = os.path.join(GIF_DIR, f'{gesture}.gif')

        # لو الـ GIF موجود مسبقاً — تخطاه
        if os.path.exists(output_path):
            print(f'  ✓  {gesture:<12} — موجود مسبقاً')
            success_count += 1
            continue

        print(f'  🔄 {gesture:<12} — جاري التحويل...')
        result = video_to_gif(video_path, output_path)

        if result:
            size_kb = os.path.getsize(output_path) // 1024
            print(f'  ✓  {gesture:<12} — تم ({size_kb} KB)')
            success_count += 1
        else:
            print(f'  ❌ {gesture:<12} — فشل التحويل')
            skip_count += 1

    print('\n' + '=' * 50)
    print(f'✓ تم بنجاح: {success_count} إشارة')
    print(f'⚠️  تم تجاهل: {skip_count} إشارة')
    print(f'📁 محفوظ في: {GIF_DIR}/')
    print('=' * 50)


if __name__ == '__main__':
    main()