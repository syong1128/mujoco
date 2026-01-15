import os

# 프로젝트 루트: mujoco_llm
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

xml_path = os.path.join(
    PROJECT_ROOT,
    "asset",
    "robotis_tb3",
    "tb3_factory.xml"
)
print("Using XML:", xml_path)

from .tb3_sim import TurtlebotFactorySim

if __name__ == "__main__":
    sim = TurtlebotFactorySim(xml_path=xml_path, use_yolo=False)
    sim.start()

