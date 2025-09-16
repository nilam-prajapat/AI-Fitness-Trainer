import numpy as np

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle


class ExerciseCounter:
    def __init__(self, name):
        self.name = name
        self.counter = 0
        self.stage = None

    def bicep_curl(self, shoulder, elbow, wrist):
        angle = calculate_angle(shoulder, elbow, wrist)
        if angle > 160:
            self.stage = "down"
        if angle < 40 and self.stage == "down":
            self.stage = "up"
            self.counter += 1
        return angle, self.counter

    def squat(self, hip, knee, ankle):
        angle = calculate_angle(hip, knee, ankle)
        if angle > 160:
            self.stage = "up"
        if angle < 90 and self.stage == "up":
            self.stage = "down"
            self.counter += 1
        return angle, self.counter

    def pushup(self, shoulder, elbow, wrist):
        angle = calculate_angle(shoulder, elbow, wrist)
        if angle > 160:
            self.stage = "up"
        if angle < 90 and self.stage == "up":
            self.stage = "down"
            self.counter += 1
        return angle, self.counter
