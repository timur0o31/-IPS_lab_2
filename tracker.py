import cv2
import numpy as np

class Tracker:
    def __init__(self, frame, roi = None):
        self.matrix = np.eye(3)
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.previous = gray
        if roi is not None:
            x,y,w,h = roi
        else:
            x,y,w,h = 0, 0, width, height
        if x < 0 or y < 0 or w < 2 or h < 2 or x + w > width or y + h > height:
            raise ValueError("Область объекта должна находиться внутри первого кадра")
        mask = np.zeros_like(gray)
        mask[y:y + h, x:x + w] = 255
        self.sift = cv2.SIFT_create(nfeatures=500)
        self.reference_points, self.descriptors = self.sift.detectAndCompute(gray, mask)
        if self.descriptors is None or len(self.reference_points) < 10:
            raise ValueError("На первом кадре слишком мало ключевых точек")
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.corners = np.float32([[x, y],[x, y + h - 1],
            [x + w - 1, y + h - 1],[x + w - 1, y]]).reshape(-1, 1, 2)
        self.points = None
        self.anchors = None
        self.misses = 0
        self.seed(gray)

    def polygon(self, matrix):
        if matrix is None or not np.isfinite(matrix).all():
            return None
        polygon = cv2.perspectiveTransform(self.corners, matrix) #см
        if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
            return None
        height, width = self.previous.shape
        area = cv2.contourArea(polygon)
        if not 400 < area < 1.5 * height * width:
            return None
        vertices = polygon.reshape(-1, 2)
        next_vertices = np.roll(vertices, 1, axis=0)
        sides = np.linalg.norm(vertices - next_vertices, axis=1) #
        if sides.min() < 1 or sides.max() / sides.min() > 6:
            return None
        x, y = vertices.T
        outside_x = (x < -width) | (x > 2 * width)
        outside_y = (y < -height) | (y > 2 * height)
        if (outside_x | outside_y).any():
            return None
        return polygon

    def seed(self, gray):
        self.points = None
        self.anchors = None
        polygon = self.polygon(self.matrix)
        if polygon is None: return
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(gray,maxCorners=200,
            qualityLevel=0.001,minDistance=5,mask=mask)
        if points is None: return
        try: inverse_matrix = np.linalg.inv(self.matrix)
        except np.linalg.LinAlgError: return
        anchors = cv2.perspectiveTransform(points, inverse_matrix)
        if not np.isfinite(anchors).all(): return
        self.points = points
        self.anchors = anchors

    def detect(self,gray):
        points, descriptors = self.sift.detectAndCompute(gray, None)
        if descriptors is None or len(points) < 15:
            return None, False
        min_matches = 14
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        good = []
        for pair in pairs:
            if len(pair) != 2:
                continue
            best, second_best = pair
            if best.distance < 0.75 * second_best.distance:
                good.append(best)
        if len(good) < min_matches:
            return None, True
        source = np.float32([self.reference_points[m.queryIdx].pt for m in good])
        target = np.float32([points[m.trainIdx].pt for m in good])
        matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 3) #
        if mask is None or mask.sum() < min_matches or self.polygon(matrix) is None:
            return None, True
        return matrix, True

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        matrix, enough_keypoints = self.detect(gray)
        mode = "detect"
        if matrix is None and self.matrix is not None and enough_keypoints:
            matrix = self.follow(gray)
            mode = "flow"
        if matrix is not None:
            self.matrix = matrix
            self.misses = 0
            if mode == "detect" or self.points is None or len(self.points) < 100:
                self.seed(gray)
        elif self.matrix is not None and self.misses < 5:
            # Короткий смаз: рамку держим, точки ищем заново на текущем кадре.
            self.misses += 1
            mode = "hold"
            self.seed(gray)
        else:
            self.matrix = None
            self.points = self.anchors = None
            mode = "lost"
        self.previous = gray
        return self.polygon(self.matrix), mode

    def follow(self,gray):
        if self.points is None or len(self.points) < 15:
            return None
        options = dict(winSize=(21, 21), maxLevel=4,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray,
                        self.points, np.empty_like(self.points), **options)
        if moved is None:
            return None
        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous,
                                moved, np.empty_like(moved), **options)
        if returned is None:
            return None
        error = np.linalg.norm(returned - self.points, axis=2).ravel()
        valid = (status.ravel() == 1) & (back_status.ravel() == 1) & (error < 2.0)
        if valid.sum() < 8:
            return None
        source, target = self.anchors[valid], moved[valid]
        matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
        if mask is None or mask.sum() < 8 or self.polygon(matrix) is None:
            return None
        keep = mask.ravel() == 1
        self.points, self.anchors = target[keep], source[keep]
        return matrix

