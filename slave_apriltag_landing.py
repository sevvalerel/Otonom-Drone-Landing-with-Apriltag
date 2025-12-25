#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import time
import cv2
import numpy as np
import math
import argparse

from geometry_msgs.msg import PoseStamped
from mavros_msgs.srv import CommandBool, SetMode
from mavros_msgs.msg import State
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class SlaveAprilTagLanding(Node):
    def __init__(self, drone_id, target_tag_id, namespace):
        super().__init__(f'slave_drone_{drone_id}')
        
        self.drone_id = drone_id
        self.target_tag_id = target_tag_id
        self.namespace = namespace
        
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        self.bridge = CvBridge()
        
        # AprilTag detector
        self.dict_apriltag = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.params = cv2.aruco.DetectorParameters_create()
        
        
        # Kamera kalibrasyonu
        self.K = np.array([[277.191, 0, 320],
                          [0, 277.191, 240],
                          [0, 0, 1]], dtype=np.float32)
        self.dist = np.zeros(5, dtype=np.float32)
        self.tag_size = 0.9
        
        # MAVROS topics (namespace'li)
        self.local_pos_pub = self.create_publisher(
            PoseStamped, f'/{namespace}/mavros/setpoint_position/local', 10)
        self.state_sub = self.create_subscription(
            State, f'/{namespace}/mavros/state', self.state_callback, qos_profile)
        self.local_pos_sub = self.create_subscription(
            PoseStamped, f'/{namespace}/mavros/local_position/pose', 
            self.position_callback, qos_profile)
        self.image_sub = self.create_subscription(
            Image, f'/{namespace}/camera/image_raw', self.image_callback, 10)
        
        self.arming_client = self.create_client(
            CommandBool, f'/{namespace}/mavros/cmd/arming')
        self.set_mode_client = self.create_client(
            SetMode, f'/{namespace}/mavros/set_mode')
        
        # State
        self.current_state = State()
        self.current_position = PoseStamped()
        self.pose = PoseStamped()
        
        # Mission state
        self.waypoints = self.generate_search_pattern()
        self.waypoint_idx = 0
        
        self.tag_target_x = None
        self.tag_target_y = None
        self.tag_found = False
        self.tag_detected_frames = 0
        self.min_detection_frames = 5
        
        self.image_width = 640
        self.image_height = 480
        
        # Initial pose
        self.pose.header.frame_id = "map"
        self.pose.pose.position.x = 0.0
        self.pose.pose.position.y = 0.0
        self.pose.pose.position.z = 3.0
        self.pose.pose.orientation.w = 1.0
        
        self.timer = None
        self.get_logger().info(
            f'[SLAVE-{drone_id}] Initialized - Target: Tag {target_tag_id}'
        )

    def generate_search_pattern(self):
        """Arama deseni"""
        waypoints = [(0.0, 0.0, 3.0)]
        for r in [3, 6, 9]:
            for i in range(8):
                a = (2 * math.pi * i) / 8
                waypoints.append((r * math.cos(a), r * math.sin(a), 3.0))
        return waypoints

    def state_callback(self, msg):
        self.current_state = msg

    def position_callback(self, msg):
        self.current_position = msg

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.image_height, self.image_width = frame.shape[:2]
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dict_apriltag, parameters=self.params)
            
            tag_detected_this_frame = False
            
            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                
                ids_flat = ids.flatten()
                for i, tag_id in enumerate(ids_flat):
                    if tag_id == self.target_tag_id:
                        tag_detected_this_frame = True
                        
                        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                            [corners[i]], self.tag_size, self.K, self.dist
                        )
                        
                        rvec = rvecs[0]
                        tvec = tvecs[0]
                        
                        cv2.drawFrameAxes(frame, self.K, self.dist, rvec, tvec, 
                                        self.tag_size * 0.5)
                        
                        corner_points = corners[i][0]
                        tag_center_x = int(np.mean(corner_points[:, 0]))
                        tag_center_y = int(np.mean(corner_points[:, 1]))
                        
                        img_center_x = self.image_width // 2
                        img_center_y = self.image_height // 2
                        offset_x = tag_center_x - img_center_x
                        offset_y = tag_center_y - img_center_y
                        
                        alt = self.current_position.pose.position.z
                        if alt > 0.5:
                            scale = alt / 400.0
                            
                            self.tag_target_x = self.current_position.pose.position.x - offset_y * scale
                            self.tag_target_y = self.current_position.pose.position.y - offset_x * scale
                            
                            self.tag_detected_frames += 1
                            
                            if self.tag_detected_frames >= self.min_detection_frames and not self.tag_found:
                                self.tag_found = True
                                self.get_logger().info(
                                    f'[SLAVE-{self.drone_id}] TAG {self.target_tag_id} LOCKED at '
                                    f'({self.tag_target_x:.2f}, {self.tag_target_y:.2f})'
                                )
                        
                        cv2.rectangle(frame, 
                                    (int(corner_points[0][0]), int(corner_points[0][1])),
                                    (int(corner_points[2][0]), int(corner_points[2][1])),
                                    (0, 255, 0), 3)
                        
                        break
            
            if not tag_detected_this_frame:
                self.tag_detected_frames = 0
            
            # Overlay
            cv2.putText(frame, f"Drone {self.drone_id} | Alt: {self.current_position.pose.position.z:.1f}m",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            status = f"LANDING TAG {self.target_tag_id}" if self.tag_found else f"SEARCH TAG {self.target_tag_id}"
            cv2.putText(frame, status, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self.tag_found else (255, 255, 0), 2)
            
            cv2.imshow(f"Drone {self.drone_id} - AprilTag", frame)
            cv2.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f"Image error: {str(e)}")

    def control_loop(self):
        self.pose.header.stamp = self.get_clock().now().to_msg()
        
        if self.tag_found:
            self.pose.pose.position.x = self.tag_target_x
            self.pose.pose.position.y = self.tag_target_y
            
            if self.pose.pose.position.z > 0.3:
                self.pose.pose.position.z -= 0.02
            else:
                self.pose.pose.position.z = 0.3
        else:
            if self.waypoint_idx < len(self.waypoints):
                tx, ty, tz = self.waypoints[self.waypoint_idx]
                dx = tx - self.current_position.pose.position.x
                dy = ty - self.current_position.pose.position.y
                dist = math.sqrt(dx*dx + dy*dy)
                
                if dist < 0.5:
                    self.waypoint_idx += 1
                else:
                    self.pose.pose.position.x = tx
                    self.pose.pose.position.y = ty
                    self.pose.pose.position.z = tz
            else:
                self.waypoint_idx = 0
        
        self.local_pos_pub.publish(self.pose)

    def initialize(self):
        self.get_logger().info(f'[SLAVE-{self.drone_id}] Waiting for connection...')
        while rclpy.ok() and not self.current_state.connected:
            rclpy.spin_once(self, timeout_sec=0.1)
        
        self.get_logger().info(f'[SLAVE-{self.drone_id}] Connected')
        for _ in range(100):
            self.local_pos_pub.publish(self.pose)
            rclpy.spin_once(self, timeout_sec=0.01)
            time.sleep(0.05)
        
        # OFFBOARD
        if self.set_mode_client.wait_for_service(timeout_sec=2.0):
            req = SetMode.Request()
            req.custom_mode = 'OFFBOARD'
            future = self.set_mode_client.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        
        # ARM
        if self.arming_client.wait_for_service(timeout_sec=2.0):
            req = CommandBool.Request()
            req.value = True
            future = self.arming_client.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        
        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info(f'[SLAVE-{self.drone_id}] Mission started')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--drone-id', type=int, required=True)
    parser.add_argument('--target-tag', type=int, required=True)
    parser.add_argument('--namespace', type=str, required=True)
    args = parser.parse_args()
    
    rclpy.init()
    drone = SlaveAprilTagLanding(args.drone_id, args.target_tag, args.namespace)
    
    try:
        drone.initialize()
        rclpy.spin(drone)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        drone.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()