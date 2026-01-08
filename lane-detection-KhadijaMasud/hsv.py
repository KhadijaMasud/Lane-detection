import cv2
import numpy as np

def to_hsv_and_binary(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return hsv, np.ones((img.shape[0], img.shape[1]), dtype=np.uint8)

def smooth(img):
    return cv2.GaussianBlur(img, (5,5), 1.5)

def keep_lane_colors(hsv):
    # Yellow range
    yellow_low = np.array([15, 100, 100])
    yellow_high = np.array([35, 255, 255])
    
    # White range
    white_low = np.array([0, 0, 200])
    white_high = np.array([180, 50, 255])
    
    yellow_mask = cv2.inRange(hsv, yellow_low, yellow_high)
    white_mask = cv2.inRange(hsv, white_low, white_high)
    
    combined_mask = cv2.bitwise_or(yellow_mask, white_mask)
    return combined_mask
