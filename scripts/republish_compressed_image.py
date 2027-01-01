#!/usr/bin/env python3
"""Decode ROS1 JPEG/PNG camera messages while retaining sensor timestamps."""
import sys

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage, Image


def main():
    topic = sys.argv[1].rstrip('/')
    max_rate = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    crop = tuple(map(int, sys.argv[3:7])) if len(sys.argv) >= 7 else None
    rospy.init_node('scanner_republish')
    bridge = CvBridge()
    publisher = rospy.Publisher(topic, Image, queue_size=20)
    last_stamp = [None]

    def callback(message):
        stamp = message.header.stamp.to_sec()
        if last_stamp[0] is not None and max_rate > 0 and stamp - last_stamp[0] < 1 / max_rate - 1e-6:
            return
        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            rospy.logerr('Cannot decode compressed image on %s', topic)
            return
        if crop:
            x, y, width, height = crop
            if image.shape[:2] != (height + 2 * y, width + 2 * x):
                rospy.logerr('Unexpected navigation frame size on %s', topic)
                return
            image = image[y:y + height, x:x + width].copy()
        raw = bridge.cv2_to_imgmsg(image, encoding='bgr8')
        raw.header = message.header
        publisher.publish(raw)
        last_stamp[0] = stamp

    rospy.Subscriber(topic + '/compressed', CompressedImage, callback, queue_size=20,
                     buff_size=32 * 1024 * 1024)
    rospy.spin()


if __name__ == '__main__':
    main()
