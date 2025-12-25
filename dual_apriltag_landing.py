#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import time
import cv2
import numpy as np
import math
import threading
import os

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleStatus,
    VehicleLocalPosition,
    VehicleCommandAck,
    TimesyncStatus,
)
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class OffboardControlWithAprilTag(Node):
    def __init__(self, drone_id, px4_namespace, camera_namespace):
        super().__init__(f"offboard_drone_{drone_id}")

        self.drone_id = drone_id
        self.px4_namespace = px4_namespace
        self.camera_namespace = camera_namespace

        # QoS profilleri
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.bridge = CvBridge()
        
        # AprilTag detector
        self.dict_apriltag = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.params = cv2.aruco.DetectorParameters_create()
        
        # Hangi tag'e ineceğiz (drone_id ile aynı: Drone 1→Tag 0, Drone 2→Tag 1, Drone 3→Tag 2)
        self.target_tag_id = drone_id - 1
        
        # Kamera kalibrasyonu
        self.K = np.array([[277.191, 0, 320], [0, 277.191, 240], [0, 0, 1]], dtype=np.float32)
        self.dist = np.zeros(5, dtype=np.float32)
        self.tag_size = 0.9

        # Publishers
        self.offboard_pub = self.create_publisher(
            OffboardControlMode,
            f"/{px4_namespace}/fmu/in/offboard_control_mode",
            qos_profile,
        )
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint,
            f"/{px4_namespace}/fmu/in/trajectory_setpoint",
            qos_profile,
        )
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, f"/{px4_namespace}/fmu/in/vehicle_command", qos_profile
        )

        # Subscribers
        self.vehicle_status_sub = self.create_subscription(
            VehicleStatus,
            f"/{px4_namespace}/fmu/out/vehicle_status_v1",
            self.vehicle_status_callback,
            qos_profile,
        )
        self.vehicle_local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            f"/{px4_namespace}/fmu/out/vehicle_local_position_v1",
            self.vehicle_local_position_callback,
            qos_profile,
        )
        self.timesync_sub = self.create_subscription(
            TimesyncStatus,
            f"/{px4_namespace}/fmu/out/timesync_status",
            self.timesync_callback,
            qos_profile,
        )
        self.image_sub = self.create_subscription(
            Image, f"/{camera_namespace}/camera/image_raw", self.image_callback, 10
        )

        # State variables
        self.vehicle_status = VehicleStatus()
        self.current_position = VehicleLocalPosition()
        self.timestamp = 0

        # SITL SPAWN OFFSET
        self.start_y = (drone_id - 1) * 3.0  # Drone 1→0, Drone 2→3, Drone 3→6
        
        self.get_logger().info(f"[Drone {drone_id}] Initialized at y={self.start_y}")

        # Waypoint ve hedef değişkenleri
        self.waypoints = self.generate_search_pattern(self.start_y)
        self.waypoint_idx = 0

        # AprilTag tespit değişkenleri
        self.tag_target_x = None
        self.tag_target_y = None
        self.tag_found = False
        self.tag_detection_count = 0
        self.tag_lost_count = 0

        # Görüntü boyutları
        self.image_width = 640
        self.image_height = 480

        # Hedef pozisyonlar (NED koordinat sistemi)
        self.target_x = 0.0
        self.target_y = self.start_y
        self.target_z = -2.5  # NED: negatif yukarı

        # State machine
        self.state = "INIT"
        self.offboard_setpoint_counter = 0
        self.start_time = 0

        # Kamera görüntüsü için thread-safe lock
        self.camera_lock = threading.Lock()
        self.latest_image = None

        # Timer - kontrol döngüsü (50Hz)
        self.timer = self.create_timer(0.02, self.control_loop)

    def generate_search_pattern(self, y_offset):
        """Dairesel arama paterni oluştur"""
        waypoints = [(0.0, y_offset, -2.5)]

        # İki farklı yarıçapta dairesel arama
        for radius in [3.0, 6.0]:
            for i in range(8):
                angle = (2 * math.pi * i) / 8
                x = radius * math.cos(angle)
                y = y_offset + radius * math.sin(angle)
                waypoints.append((x, y, -2.5))

        return waypoints

    def timesync_callback(self, msg):
        self.timestamp = msg.timestamp

    def vehicle_status_callback(self, msg):
        self.vehicle_status = msg

    def vehicle_local_position_callback(self, msg):
        self.current_position = msg

    def image_callback(self, msg):
        """AprilTag tespiti"""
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
                        self.tag_detection_count += 1
                        
                        # Pose estimation
                        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                            [corners[i]], self.tag_size, self.K, self.dist)
                        
                        rvec = rvecs[0]
                        tvec = tvecs[0]
                        
                        cv2.drawFrameAxes(frame, self.K, self.dist, rvec, tvec, self.tag_size * 0.5)
                        
                        # Tag merkezi
                        corner_points = corners[i][0]
                        tag_center_x = int(np.mean(corner_points[:, 0]))
                        tag_center_y = int(np.mean(corner_points[:, 1]))
                        
                        # Offset hesapla
                        cx = self.image_width // 2
                        cy = self.image_height // 2
                        off_x = tag_center_x - cx
                        off_y = tag_center_y - cy
                        
                        # Altitude
                        alt = -getattr(self.current_position, "z", -1.0)
                        if alt > 0.5:
                            scale = alt / 400.0
                            
                            self.tag_target_x = self.current_position.x - off_y * scale
                            self.tag_target_y = self.current_position.y - off_x * scale
                            
                            if self.tag_detection_count >= 10 and not self.tag_found:
                                self.tag_found = True
                                self.get_logger().info(
                                    f"[Drone {self.drone_id}] ✅ TAG {self.target_tag_id} LOCKED at "
                                    f"({self.tag_target_x:.2f}, {self.tag_target_y:.2f})"
                                )
                        
                        # Görselleştirme
                        cv2.rectangle(frame, 
                                    (int(corner_points[0][0]), int(corner_points[0][1])),
                                    (int(corner_points[2][0]), int(corner_points[2][1])),
                                    (0, 255, 0), 3)
                        cv2.circle(frame, (tag_center_x, tag_center_y), 5, (0, 0, 255), -1)
                        
                        break
            
            if not tag_detected_this_frame:
                if self.tag_found:
                    self.tag_lost_count += 1
            else:
                self.tag_lost_count = 0
            
            # UI
            altitude = -getattr(self.current_position, "z", 0.0)
            cv2.putText(frame, f"D{self.drone_id} | Alt: {altitude:.1f}m | Target Tag: {self.target_tag_id}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            if self.tag_found:
                cv2.putText(frame, f"LANDING on TAG {self.target_tag_id}", (10, 60),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, f"SEARCHING TAG {self.target_tag_id} [{self.waypoint_idx}/{len(self.waypoints)}]",
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            with self.camera_lock:
                self.latest_image = frame.copy()

        except Exception as e:
            self.get_logger().warn(f"[Drone {self.drone_id}] image_callback error: {e}")

    def send_vehicle_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.timestamp = self.timestamp
        msg.param1 = param1
        msg.param2 = param2
        msg.command = command
        msg.target_system = self.drone_id
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_pub.publish(msg)

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.timestamp
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        self.offboard_pub.publish(msg)

    def publish_trajectory_setpoint(self, x, y, z):
        msg = TrajectorySetpoint()
        msg.timestamp = self.timestamp
        msg.position = [float(x), float(y), float(z)]
        msg.yaw = 0.0
        self.trajectory_pub.publish(msg)

    def control_loop(self):
        """Ana kontrol döngüsü"""
        
        self.publish_offboard_control_mode()
        self.publish_trajectory_setpoint(self.target_x, self.target_y, self.target_z)
        
        # STATE MACHINE
        if self.state == "INIT":
            self.offboard_setpoint_counter += 1
            if self.offboard_setpoint_counter == 100:
                self.get_logger().info(f"[Drone {self.drone_id}] Setting OFFBOARD mode...")
                self.send_vehicle_command(176, 1.0, 6.0)  # OFFBOARD
            elif self.offboard_setpoint_counter == 110:
                self.get_logger().info(f"[Drone {self.drone_id}] Sending ARM command...")
                self.send_vehicle_command(400, 1.0)  # ARM
                self.state = "TAKEOFF"
                self.start_time = time.time()
                self.get_logger().info(f"[Drone {self.drone_id}] Arming...")
                self.send_vehicle_command(400, 1.0)  # ARM
                self.state = "TAKEOFF"
                self.start_time = time.time()

        elif self.state == "TAKEOFF":
            elapsed = time.time() - self.start_time
            if elapsed < 10.0:
                self.target_z = -min(2.5, elapsed * 0.25)
                self.target_x = 0.0
                self.target_y = self.start_y
            else:
                self.target_z = -2.5
                self.state = "MISSION"
                self.get_logger().info(f"[Drone {self.drone_id}] 🚁 Takeoff complete → MISSION")

        elif self.state == "MISSION":
            if self.tag_found:
                self.state = "APPROACH"
                self.get_logger().info(f"[Drone {self.drone_id}] TAG FOUND → APPROACH")
            elif self.waypoint_idx < len(self.waypoints):
                tx, ty, tz = self.waypoints[self.waypoint_idx]
                dx = tx - getattr(self.current_position, "x", 0.0)
                dy = ty - getattr(self.current_position, "y", 0.0)
                dist = math.sqrt(dx * dx + dy * dy)

                if dist < 0.5:
                    self.waypoint_idx += 1
                    if self.waypoint_idx < len(self.waypoints):
                        self.get_logger().info(
                            f"[Drone {self.drone_id}] WP {self.waypoint_idx}/{len(self.waypoints)}"
                        )
                else:
                    self.target_x = tx
                    self.target_y = ty
                    self.target_z = tz
            else:
                self.waypoint_idx = 0  # Restart search

        elif self.state == "APPROACH":
            if self.tag_target_x is not None:
                current_x = getattr(self.current_position, "x", 0.0)
                current_y = getattr(self.current_position, "y", 0.0)
                current_z = getattr(self.current_position, "z", 0.0)
                
                dx = self.tag_target_x - current_x
                dy = self.tag_target_y - current_y
                dist = math.sqrt(dx * dx + dy * dy)

                if dist < 0.5:
                    current_alt = abs(current_z)
                    if current_alt > 1.5:
                        self.target_x = self.tag_target_x
                        self.target_y = self.tag_target_y
                        self.target_z = current_z + 0.04  # Descend slowly
                    else:
                        self.state = "LAND"
                        self.get_logger().info(f"[Drone {self.drone_id}] ✅ Starting LAND")
                else:
                    # Approach slowly
                    self.target_x = current_x + dx * 0.1
                    self.target_y = current_y + dy * 0.1
                    self.target_z = -2.0

        elif self.state == "LAND":
            current_alt = abs(getattr(self.current_position, "z", 0.0))
            
            if self.tag_target_x is not None and self.tag_lost_count < 50:
                self.target_x = self.tag_target_x
                self.target_y = self.tag_target_y
            
            if current_alt > 0.3:
                self.target_z += 0.004  # Descend
            else:
                self.send_vehicle_command(85)  # NAV_LAND
                self.get_logger().info(f"[Drone {self.drone_id}] ✅ LANDED")
                self.state = "LANDED"

    def get_latest_image(self):
        with self.camera_lock:
            return self.latest_image.copy() if self.latest_image is not None else None


def camera_display_thread(drones):
    while rclpy.ok():
        images_displayed = False
        for drone in drones:
            img = drone.get_latest_image()
            if img is not None:
                cv2.imshow(f"Drone {drone.drone_id}", img)
                images_displayed = True

        if images_displayed:
            if cv2.waitKey(30) == 27:
                break
        else:
            time.sleep(0.1)
    cv2.destroyAllWindows()


def main():
    rclpy.init()

    print("=" * 60)
    print("🚁 Multi-Drone AprilTag Landing System")
    print("=" * 60)
    print("  Drone 1 → Tag 0")
    print("  Drone 2 → Tag 1")
    print("  Drone 3 → Tag 2")
    print("=" * 60)

    drone1 = OffboardControlWithAprilTag(1, "px4_1", "camera_2")
    drone2 = OffboardControlWithAprilTag(2, "px4_2", "camera_3")
    drone3 = OffboardControlWithAprilTag(3, "px4_3", "camera_4")

    drones = [drone1, drone2, drone3]

    executor = rclpy.executors.MultiThreadedExecutor()
    for drone in drones:
        executor.add_node(drone)

    executor_thread = threading.Thread(target=executor.spin, daemon=True)
    executor_thread.start()

    try:
        camera_display_thread(drones)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        cv2.destroyAllWindows()
        for drone in drones:
            drone.destroy_node()
        executor.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
