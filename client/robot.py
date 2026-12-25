"""Unitree Go2 motion commands and LiDAR odometry over ROS 2."""

import json
import math
import threading
import time

import numpy as np

from Compass.client.control import PIDController


class UnitreeGo2RobotController:
    def __init__(self):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.signals import SignalHandlerOptions
        from unitree_api.msg import Request, RequestHeader

        self._rclpy = rclpy
        self._Request = Request
        self._RequestHeader = RequestHeader
        self._command_lock = threading.Lock()
        self.interrupted = threading.Event()
        self._ready = threading.Event()
        self._measurement = None
        self.pid = PIDController()
        # Let the client stop the robot before shutting down ROS on Ctrl+C.
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self._node = rclpy.create_node('compass_client')
        self._publisher = self._node.create_publisher(Request, '/api/sport/request', 5)
        self._node.create_subscription(Odometry, '/utlidar/robot_odom', self._on_odom, 10)
        self._thread = threading.Thread(target=rclpy.spin, args=(self._node,), daemon=True)
        self._thread.start()
        try:
            if not self._ready.wait(2.0):
                raise RuntimeError('No odometry on /utlidar/robot_odom')
            self.homo_goal = self.get_homo_odom()
        except BaseException:
            self.close()
            raise

    def _on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        c, s = math.cos(yaw), math.sin(yaw)
        pose = np.array([[c, -s, 0, p.x], [s, c, 0, p.y], [0, 0, 1, p.z], [0, 0, 0, 1]])
        velocity = np.array([msg.twist.twist.linear.x, msg.twist.twist.angular.z])
        if np.isfinite(pose).all() and np.isfinite(velocity).all():
            self._measurement = time.monotonic(), pose, velocity
            self._ready.set()

    def _read_odom(self):
        timestamp, pose, velocity = self._measurement
        if time.monotonic() - timestamp > 0.5:
            self.interrupt()
            raise RuntimeError('Odometry stream stalled')
        return pose, velocity

    def get_homo_odom(self):
        return self._read_odom()[0].copy()

    def get_pose(self):
        pose = self.get_homo_odom()
        return float(pose[0, 3]), float(pose[1, 3]), math.atan2(pose[1, 0], pose[0, 0])

    def _send_velocity(self, vx, vy, vyaw):
        header = self._RequestHeader()
        header.identity._api_id = 1008  # Unitree Sport Move
        header.identity.id = time.monotonic_ns()
        parameter = json.dumps(dict(x=float(vx), y=float(vy), z=float(vyaw)), allow_nan=False)
        with self._command_lock:
            if self.interrupted.is_set() and (vx or vy or vyaw):
                return
            self._publisher.publish(self._Request(parameter=parameter, header=header))

    def stop(self):
        for _ in range(3):
            self._send_velocity(0, 0, 0)
            time.sleep(0.02)

    def interrupt(self):
        with self._command_lock:
            self.interrupted.set()
        self.stop()

    def resume_from_observation(self):
        self.homo_goal = self.get_homo_odom()
        self.interrupted.clear()

    def apply(self, dx, dy, dyaw):
        if self.interrupted.is_set():
            return
        c, s = math.cos(dyaw), math.sin(dyaw)
        delta = np.array([[c, -s, 0, dx], [s, c, 0, dy], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.homo_goal = self.homo_goal @ delta
        for _ in range(25):
            if self.interrupted.is_set():
                return
            pose, velocity = self._read_odom()
            v, w, distance, turn = self.pid.solve(pose, self.homo_goal, velocity)
            if abs(distance) < 0.1 and abs(turn) < 0.1:
                break
            self._send_velocity(v, 0, w)
            self.interrupted.wait(0.1)
        self._send_velocity(0, 0, 0)
        self.interrupted.wait(0.5)

    def close(self):
        try:
            self.interrupt()
        finally:
            self._rclpy.shutdown()
            self._thread.join()
            self._node.destroy_node()
