"""Launch file for the drone_agent pipeline.

Launches:
1. ros_gz_bridge — bridges Gazebo camera to ROS2
2. yolo_detector — runs YOLOv8 on camera images
3. brain_node — orchestrates LLM + PX4 control

Prerequisites (run in separate terminals):
- PX4 SITL: cd PX4-Autopilot && make px4_sitl gz_x500_mono_cam
- uXRCE-DDS: MicroXRCEAgent udp4 -p 8888
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        # --- Arguments ---
        DeclareLaunchArgument(
            'camera_topic', default_value='/camera',
            description='Gazebo camera topic name',
        ),
        DeclareLaunchArgument(
            'yolo_model', default_value='yolov8n.pt',
            description='YOLO model file (e.g. yolov8n.pt, yolov8s.pt)',
        ),
        DeclareLaunchArgument(
            'llm_interval', default_value='7.0',
            description='Seconds between periodic LLM re-evaluation calls',
        ),

        DeclareLaunchArgument(
            'ollama_model', default_value='qwen2.5:32b',
            description='Ollama model used by brain_node',
        ),
        DeclareLaunchArgument(
            'ollama_url', default_value='http://localhost:11434',
            description='Ollama server URL',
        ),

        DeclareLaunchArgument(
            'yolo_server_url', default_value='',
            description='Send frames to yolo_server.py at this URL (e.g. on a GPU); empty = run YOLO here',
        ),
        DeclareLaunchArgument(
            'yolo_classes', default_value='',
            description='Only detect these classes, e.g. "person,car,truck,bicycle"; empty = all 80',
        ),
        DeclareLaunchArgument(
            'yolo_ignore_classes', default_value='airplane,kite',
            description="Classes to drop. The drone's own propellers are in view and YOLO calls them airplanes or kites",
        ),
        DeclareLaunchArgument(
            'yolo_imgsz', default_value='640',
            description='YOLO input size; 960 or 1280 finds smaller (further) objects but is slower',
        ),
        DeclareLaunchArgument(
            'yolo_skip_frames', default_value='2',
            description='Process 1 of every N+1 camera frames',
        ),
        DeclareLaunchArgument(
            'follow_distance', default_value='8.0',
            description='Follow distance in metres (minimum 5)',
        ),
        DeclareLaunchArgument(
            'camera_pitch_deg', default_value='0.0',
            description='Camera tilt in degrees, positive = down (see scripts/tilt_camera.py)',
        ),
        DeclareLaunchArgument(
            'follow_altitude', default_value='5.0',
            description='Follow altitude in metres above home (minimum 3)',
        ),

        # --- Gazebo camera bridge ---
        ExecuteProcess(
            cmd=[
                'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                '/camera@sensor_msgs/msg/Image@gz.msgs.Image',
            ],
            output='screen',
        ),

        # --- YOLO detection node ---
        Node(
            package='drone_agent',
            executable='yolo_detector',
            name='yolo_detector',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('yolo_model'),
                'confidence_threshold': 0.5,
                'camera_topic': LaunchConfiguration('camera_topic'),
                'skip_frames': ParameterValue(LaunchConfiguration('yolo_skip_frames'), value_type=int),
                'inference_url': LaunchConfiguration('yolo_server_url'),
                'tracking': True,
                'imgsz': ParameterValue(LaunchConfiguration('yolo_imgsz'), value_type=int),
                'ignore_classes': LaunchConfiguration('yolo_ignore_classes'),
                'classes': LaunchConfiguration('yolo_classes'),
            }],
        ),

        # --- Brain node ---
        Node(
            package='drone_agent',
            executable='brain_node',
            name='brain_node',
            output='screen',
            parameters=[{
                'llm_interval_sec': LaunchConfiguration('llm_interval'),
                'offboard_rate_hz': 10.0,
                'ollama_model': LaunchConfiguration('ollama_model'),
                'ollama_url': LaunchConfiguration('ollama_url'),
                'follow_distance': ParameterValue(LaunchConfiguration('follow_distance'), value_type=float),
                'follow_altitude': ParameterValue(LaunchConfiguration('follow_altitude'), value_type=float),
                'camera_pitch_deg': ParameterValue(LaunchConfiguration('camera_pitch_deg'), value_type=float),
            }],
        ),
    ])
