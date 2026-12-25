"""Compass 1 client for a Unitree Go2 with an OpenCV camera and LiDAR odometry."""

import argparse
import base64
import io
import time

from PIL import Image

from Compass.client.policy import is_keyframe, process_actions, relative_pose
from Compass.client.robot import UnitreeGo2RobotController
from Compass.client.session import EpisodeWebSocket


class OpenCVCamera:
    def __init__(self):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError('Cannot open camera 0')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        for _ in range(10):
            self.cap.read()
            time.sleep(0.05)

    def read(self):
        for _ in range(5):
            self.cap.grab()
        for _ in range(5):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                return self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
            time.sleep(0.1)
        raise RuntimeError('Camera read failed')

    def release(self):
        self.cap.release()


def view(image, pose):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, 'JPEG', quality=95)
    return {'image': base64.b64encode(buf.getvalue()).decode('ascii'), 'pose': pose}


def navigate(camera, robot, session):
    image = camera.read()
    origin = robot.get_homo_odom()
    pose = relative_pose(origin, origin)
    last_keyframe = None
    pending = []
    for step in range(1, 101):
        keep = is_keyframe(pose, last_keyframe)
        if keep:
            last_keyframe = pose
        reply = session.step(dict(current_view=view(image, pose), keyframes=pending, current_is_keyframe=keep))
        pending = []
        actions = process_actions(reply['actions'])
        print(f'Step {step}: selected {len(actions)} actions')
        for i, action in enumerate(actions):
            if robot.interrupted.is_set():
                break
            robot.apply(*action)
            if robot.interrupted.is_set():
                break
            image = camera.read()
            pose = relative_pose(origin, robot.get_homo_odom())
            # The last view becomes the next observation, not an intermediate keyframe.
            if i < len(actions) - 1 and is_keyframe(pose, last_keyframe):
                pending.append(view(image, pose))
                last_keyframe = pose

        if session.wait_stop():
            print('Navigation complete')
            break
        if robot.interrupted.is_set():
            # After reconnecting, reobserve rather than replaying a partial chunk.
            image = camera.read()
            pose = relative_pose(origin, robot.get_homo_odom())
            robot.resume_from_observation()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True, help='ws://<server-ip>:5811')
    parser.add_argument('--instruction', required=True, help='Full navigation instruction')
    parser.add_argument('--stages', nargs='+', help='One quoted string per stage, in order. Defaults to the full instruction.')
    args = parser.parse_args()

    camera = OpenCVCamera()
    try:
        robot = UnitreeGo2RobotController()
        try:
            with EpisodeWebSocket(args.server, robot.stop, interrupt_motion=robot.interrupt) as session:
                session.reset(args.instruction, args.stages)
                navigate(camera, robot, session)
                robot.stop()
                session.flush()
        finally:
            robot.close()
    finally:
        camera.release()


if __name__ == '__main__':
    main()
