
import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ---------- Config (edit these) ----------
mode = "webcam"   # "webcam", "image", or "video"
exercise_name = "bicep_curl"  # "bicep_curl", "squat", "pushup"
image_path = "demo_image.jpg"  # used if mode == "image"
video_path = "demo_input.mp4"  # used if mode == "video"
save_output = False            # if True, will save processed video when mode == "video"
output_path = "processed_output.mp4"

# Face anonymize options: "none", "blur", "pixelate", "emoji", "cartoon"
face_anonymize_mode = "emoji"
emoji_path = "emoji.png"  # optional emoji image (with alpha) for emoji overlay

# ---------- Helpers & ExerciseCounter ----------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

class DualExerciseCounter:
    def __init__(self, name):
        self.name = name
        self.left_stage = None
        self.right_stage = None
        self.left_reps = 0
        self.right_reps = 0

    def _angle(self, a, b, c):
        a = np.array(a); b = np.array(b); c = np.array(c)
        ba = a - b; bc = c - b
        if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
            return 0.0
        cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        cosang = np.clip(cosang, -1.0, 1.0)
        return np.degrees(np.arccos(cosang))

    def bicep_curl_side(self, shoulder, elbow, wrist, stage, reps):
        ang = self._angle(shoulder, elbow, wrist)
        if ang > 140:
            stage = "down"
        if ang < 50 and stage == "down":
            stage = "up"
            reps += 1
        return int(ang), stage, reps

    def squat_side(self, hip, knee, ankle, stage, reps):
        ang = self._angle(hip, knee, ankle)
        if ang > 160:
            stage = "up"
        if ang < 100 and stage == "up":
            stage = "down"
            reps += 1
        return int(ang), stage, reps

    def pushup_side(self, shoulder, elbow, wrist, stage, reps):
        ang = self._angle(shoulder, elbow, wrist)
        if ang > 150:
            stage = "up"
        if ang < 90 and stage == "up":
            stage = "down"
            reps += 1
        return int(ang), stage, reps

# anonymization helpers
def blur_face(image, bbox, ksize=(45,45)):
    x1,y1,x2,y2 = bbox
    face = image[y1:y2, x1:x2]
    if face.size == 0:
        return image
    face = cv2.GaussianBlur(face, ksize, 0)
    image[y1:y2, x1:x2] = face
    return image

def pixelate_face(image, bbox, blocks=10):
    x1,y1,x2,y2 = bbox
    face = image[y1:y2, x1:x2]
    if face.size == 0:
        return image
    (h,w) = face.shape[:2]
    small = cv2.resize(face, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
    face = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    image[y1:y2, x1:x2] = face
    return image

def emoji_overlay(image, bbox, emoji_path="emoji.png"):
    x1,y1,x2,y2 = bbox
    try:
        emoji = cv2.imread(emoji_path, cv2.IMREAD_UNCHANGED)
        if emoji is None:
            # fallback: draw simple smiley
            cx, cy = (x1+x2)//2, (y1+y2)//2
            rad = max(10, (x2-x1)//2)
            cv2.circle(image, (cx, cy), rad, (0,230,230), -1)
            cv2.circle(image, (cx-20, cy-10), 6, (0,0,0), -1)
            cv2.circle(image, (cx+20, cy-10), 6, (0,0,0), -1)
            cv2.ellipse(image, (cx, cy+8), (rad//2, rad//3), 0, 0, 180, (0,0,0), 3)
            return image
        # resize emoji to bbox size
        eh = y2-y1; ew = x2-x1
        emoji = cv2.resize(emoji, (ew, eh))
        if emoji.shape[2] == 4:
            alpha = emoji[:,:,3] / 255.0
            for c in range(3):
                image[y1:y2, x1:x2, c] = (alpha * emoji[:,:,c] + (1-alpha) * image[y1:y2, x1:x2, c])
        else:
            image[y1:y2, x1:x2] = emoji
    except Exception as e:
        print("Emoji overlay error:", e)
    return image

def face_bbox_from_mesh(landmarks, img_w, img_h):
    xs = [int(l.x * img_w) for l in landmarks]
    ys = [int(l.y * img_h) for l in landmarks]
    x1 = max(0, min(xs) - 10)
    y1 = max(0, min(ys) - 10)
    x2 = min(img_w, max(xs) + 10)
    y2 = min(img_h, max(ys) + 10)
    return x1, y1, x2, y2

# ---------- Input / Output setup ----------
if mode == "webcam":
    cap = cv2.VideoCapture(0)
elif mode == "video":
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
elif mode == "image":
    frame_static = cv2.imread(image_path)
    if frame_static is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    cap = None
else:
    raise ValueError("mode must be 'webcam', 'video' or 'image'")

writer = None
if mode == "video" and save_output:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

exercise = DualExerciseCounter(exercise_name)

# mediapipe tools
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ---------- Main loop ----------
prev_time = 0
# NARROW bar config change (as you requested)
BAR_WIDTH = 18  # narrow outline width
BAR_SPACING = 8

try:
    while True:
        if mode in ("webcam", "video"):
            ret, frame = cap.read()
            if not ret:
                break
            image = frame.copy()
        else:
            image = frame_static.copy()

        img_h, img_w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        pose_res = pose.process(rgb)
        face_res = face_mesh.process(rgb)

        # Face anonymization if found
        if face_res.multi_face_landmarks:
            mesh = face_res.multi_face_landmarks[0].landmark
            bbox = face_bbox_from_mesh(mesh, img_w, img_h)
            x1,y1,x2,y2 = bbox
            x1,x2 = max(0,x1), min(img_w,x2)
            y1,y2 = max(0,y1), min(img_h,y2)

            if face_anonymize_mode == "blur":
                image = blur_face(image, (x1,y1,x2,y2), ksize=(45,45))
            elif face_anonymize_mode == "pixelate":
                image = pixelate_face(image, (x1,y1,x2,y2), blocks=12)
            elif face_anonymize_mode == "emoji":
                image = emoji_overlay(image, (x1,y1,x2,y2), emoji_path=emoji_path)
            elif face_anonymize_mode == "cartoon":
                cv2.circle(image, ((x1+x2)//2, (y1+y2)//2), (x2-x1)//2, (200,180,0), -1)
                cv2.circle(image, ((x1+x2)//2 - 18, (y1+y2)//2 - 8), 5, (0,0,0), -1)
                cv2.circle(image, ((x1+x2)//2 + 18, (y1+y2)//2 - 8), 5, (0,0,0), -1)

        # Pose and counters
        if pose_res.pose_landmarks:
            landmarks = pose_res.pose_landmarks.landmark
            def lm(idx):
                return [landmarks[idx.value].x, landmarks[idx.value].y]

            # left
            l_sh = lm(mp_pose.PoseLandmark.LEFT_SHOULDER)
            l_el = lm(mp_pose.PoseLandmark.LEFT_ELBOW)
            l_wr = lm(mp_pose.PoseLandmark.LEFT_WRIST)
            # right
            r_sh = lm(mp_pose.PoseLandmark.RIGHT_SHOULDER)
            r_el = lm(mp_pose.PoseLandmark.RIGHT_ELBOW)
            r_wr = lm(mp_pose.PoseLandmark.RIGHT_WRIST)

            if exercise_name == "bicep_curl":
                l_ang, exercise.left_stage, exercise.left_reps = exercise.bicep_curl_side(l_sh, l_el, l_wr,
                                                                                           exercise.left_stage,
                                                                                           exercise.left_reps)
                r_ang, exercise.right_stage, exercise.right_reps = exercise.bicep_curl_side(r_sh, r_el, r_wr,
                                                                                             exercise.right_stage,
                                                                                             exercise.right_reps)
                min_ang, max_ang = 40, 160
            elif exercise_name == "squat":
                l_hip = lm(mp_pose.PoseLandmark.LEFT_HIP)
                l_knee = lm(mp_pose.PoseLandmark.LEFT_KNEE)
                l_ank = lm(mp_pose.PoseLandmark.LEFT_ANKLE)
                r_hip = lm(mp_pose.PoseLandmark.RIGHT_HIP)
                r_knee = lm(mp_pose.PoseLandmark.RIGHT_KNEE)
                r_ank = lm(mp_pose.PoseLandmark.RIGHT_ANKLE)
                l_ang, exercise.left_stage, exercise.left_reps = exercise.squat_side(l_hip, l_knee, l_ank,
                                                                                     exercise.left_stage,
                                                                                     exercise.left_reps)
                r_ang, exercise.right_stage, exercise.right_reps = exercise.squat_side(r_hip, r_knee, r_ank,
                                                                                       exercise.right_stage,
                                                                                       exercise.right_reps)
                min_ang, max_ang = 90, 170
            else:  # pushup
                l_ang, exercise.left_stage, exercise.left_reps = exercise.pushup_side(l_sh, l_el, l_wr,
                                                                                      exercise.left_stage,
                                                                                      exercise.left_reps)
                r_ang, exercise.right_stage, exercise.right_reps = exercise.pushup_side(r_sh, r_el, r_wr,
                                                                                        exercise.right_stage,
                                                                                        exercise.right_reps)
                min_ang, max_ang = 90, 160

            # progress mapping
            l_progress = int(np.interp(l_ang, (min_ang, max_ang), (100, 0)))
            r_progress = int(np.interp(r_ang, (min_ang, max_ang), (100, 0)))
            l_progress = np.clip(l_progress, 0, 100)
            r_progress = np.clip(r_progress, 0, 100)

            # draw pose landmarks
            mp_drawing.draw_landmarks(image, pose_res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))

            # Reps text top-left
            cv2.putText(image, f"Left Reps: {exercise.left_reps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(image, f"Right Reps: {exercise.right_reps}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,50,50), 2)

            # Bars on right side (narrow)
            bar_total_h = int(img_h * 0.48)
            bar_top = int(img_h * 0.12)
            # Blue filled bar (left of two)
            blue_left = int(img_w * 0.78)
            blue_right = blue_left + BAR_WIDTH
            blue_bottom = bar_top + bar_total_h
            cv2.rectangle(image, (blue_left, bar_top), (blue_right, blue_bottom), (200,50,50), 2)  # narrow outline
            blue_fill = int((r_progress/100.0) * bar_total_h)
            cv2.rectangle(image, (blue_left+2, blue_bottom-blue_fill+2), (blue_right-2, blue_bottom-2), (200,50,50), -1)

            # Green outline bar (rightmost)
            green_left = int(img_w * 0.85)
            green_right = green_left + BAR_WIDTH
            green_bottom = blue_bottom
            cv2.rectangle(image, (green_left, bar_top), (green_right, green_bottom), (50,200,50), 2)  # narrow outline
            green_fill = int((l_progress/100.0) * bar_total_h)
            cv2.rectangle(image, (green_left+2, green_bottom-green_fill+2), (green_right-2, green_bottom-2), (50,200,50), -1)

            # percent labels
            cv2.putText(image, f"{r_progress}%", (blue_left - 8, bar_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1)
            cv2.putText(image, f"{l_progress}%", (green_left - 8, bar_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1)

        # FPS display
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0.0
        prev_time = curr_time
        cv2.putText(image, f"FPS: {int(fps)}", (10, img_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        # show window
        cv2.imshow("AI Fitness Trainer (narrow bars)", image)

        # write to output file if requested
        if mode == "video" and save_output and writer is not None:
            writer.write(image)

        # key handling
        if mode == "image":
            cv2.waitKey(0)
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            timestamp = int(time.time())
            fname = f"screenshot_{timestamp}.png"
            cv2.imwrite(fname, image)
            print("Saved", fname)

finally:
    if 'cap' in locals() and cap is not None:
        cap.release()
    if 'writer' in locals() and writer is not None:
        writer.release()
    cv2.destroyAllWindows()
