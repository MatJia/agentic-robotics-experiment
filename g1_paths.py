from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR.parent / "models"
G1_MODEL_DIR = MODELS_DIR / "unitree_g1"
G1_SCENE = G1_MODEL_DIR / "scene_with_hands.xml"

if __name__ == "__main__":
    print("项目目录:", PROJECT_DIR)
    print("模型目录:", G1_MODEL_DIR)
    print("场景文件:", G1_SCENE)
    print("文件是否存在:", G1_SCENE.exists())