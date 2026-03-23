import os
from dotenv import load_dotenv

load_dotenv()

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
WINDOW_TITLE = os.getenv("WINDOW_TITLE", "AI Vision Scanner")
SHOW_FPS = os.getenv("SHOW_FPS", "true").lower() == "true"
ENABLE_SOUND = os.getenv("ENABLE_SOUND", "false").lower() == "true"
